"""The built-in speech model: which language wins, and the real model when it has been built."""

import os
import subprocess
import sys
import tempfile
import unittest
import wave

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
FOLDER = os.path.join(ROOT, "tinyasr")


class LanguageChoiceTest(unittest.TestCase):
    def test_the_surer_writing_wins(self):
        from tiny_engine import prefer_english
        self.assertFalse(prefer_english(0.6, ("مرحبا", -0.1), ("Mar habit", -0.9)))
        self.assertTrue(prefer_english(0.3, ("ويل وي", -0.9), ("Will we", -0.1)))

    def test_only_one_language_wrote_something(self):
        from tiny_engine import prefer_english
        self.assertFalse(prefer_english(0.9, ("مرحبا", -0.5), ("", 0.0)))
        self.assertTrue(prefer_english(0.1, ("", 0.0), ("Hello", -0.5)))

    def test_quiet_start_follows_the_sound(self):
        from tiny_engine import prefer_english
        self.assertFalse(prefer_english(0.4, ("", 0.0), ("", 0.0)))
        self.assertTrue(prefer_english(0.6, ("", 0.0), ("", 0.0)))

    def test_dots_nobody_said(self):
        from tiny_engine import drop_trailing_dots
        for given, want in (("in water...", "in water"), ("in water…", "in water"), ("in water.", "in water."),
                            ("really?", "really?"), ("...", ""), ("", "")):
            self.assertEqual(drop_trailing_dots(given), want)


@unittest.skipUnless(sys.platform == "darwin" and os.path.exists(os.path.join(FOLDER, "VERSION")),
                     "run tools/build_tinyasr.sh first")
class RealModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tiny_engine import TinyWhisper
        cls.model = TinyWhisper(FOLDER)

    def hear(self, audio, **kw):
        return " ".join(s.text for s in self.model.transcribe(audio, **kw)[0])

    def test_english(self):
        path = os.path.join(tempfile.mkdtemp(), "a.wav")
        subprocess.run(["say", "-o", path, "--file-format=WAVE", "--data-format=LEI16@16000",
                        "Can we move the design review to tomorrow morning"], check=True)
        with wave.open(path) as w:
            audio = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        self.assertIn("design review", self.hear(audio).lower())
        self.assertIn("design review", self.hear(audio, language="en", words=["Nitaj", "Ceen Marketing"]).lower())

    def test_nothing_said(self):
        noise = (0.01 * np.random.default_rng(0).standard_normal(32000)).astype(np.float32)
        for audio in (np.zeros(0, np.float32), np.zeros(32000, np.float32), noise):
            self.assertEqual(self.hear(audio), "")


if __name__ == "__main__":
    unittest.main()
