"""
The built-in speech model: Telegram's TinyASR (Apache-2.0), about 90 MB for Arabic and English.
Runs on the processor, works offline, and is far better with Gulf and Omani Arabic than the
Whisper small it replaced. It writes one language per recording: the one picked in Settings,
or the one spoken.

tools/build_tinyasr.sh makes the "tinyasr" folder this loads (library and models).
"""

import ctypes as C
import json
import math
import os
import subprocess

import numpy as np

SAMPLE_RATE = 16000
HEAD = 12 * SAMPLE_RATE              # enough to tell the language, quick on a long recording
FILES = {"ar": "ar.tzf", "en": "en-es-it-pt.tzf"}
MAX_WORDS = 64                       # the library uses this many phrases

_floats = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
_SIGNATURES = {
    "tinyasr_load_file": (C.c_void_p, [C.c_char_p, C.c_char_p, C.c_char_p, C.c_size_t]),
    "tinyasr_free": (None, [C.c_void_p]),
    "tinyasr_set_threads": (None, [C.c_void_p, C.c_uint32]),
    "tinyasr_file_new": (C.c_void_p, [C.c_void_p, C.c_char_p, C.c_uint32, C.c_char_p, C.c_size_t]),
    "tinyasr_file_set_phrases": (None, [C.c_void_p, C.c_char_p, C.c_float]),
    "tinyasr_file_push": (None, [C.c_void_p, _floats, C.c_size_t]),
    "tinyasr_file_finish": (None, [C.c_void_p]),
    "tinyasr_file_next": (C.c_char_p, [C.c_void_p]),
    "tinyasr_file_score": (C.c_float, [C.c_void_p, C.c_void_p]),
    "tinyasr_file_free": (None, [C.c_void_p]),
    "tinylid_load": (C.c_void_p, [C.c_char_p, C.c_size_t]),
    "tinylid_free": (None, [C.c_void_p]),
    "tinylid_set_vad": (C.c_int32, [C.c_void_p, C.c_char_p, C.c_size_t]),
    "tinylid_set_threads": (None, [C.c_void_p, C.c_uint32]),
    "tinylid_num_languages": (C.c_uint32, [C.c_void_p]),
    "tinylid_language": (C.c_char_p, [C.c_void_p, C.c_uint32]),
    "tinylid_speech": (C.c_int64, [C.c_void_p, _floats, C.c_size_t, _floats]),
    "tinylid_predict_parallel": (C.c_int32, [C.c_void_p, _floats, C.c_size_t, C.c_uint32, C.c_int32, _floats]),
    "tinylid_restrict": (C.c_int32, [C.c_void_p, _floats, C.c_char_p, _floats]),
}


def _fast_cores():
    try:
        out = subprocess.run(["sysctl", "-n", "hw.perflevel0.physicalcpu"], capture_output=True, text=True, timeout=5)
        return max(1, int(out.stdout))
    except (OSError, ValueError, subprocess.SubprocessError):
        return 2


def prefer_english(p, ar, en):
    """Which writing wins. `p`: how likely English is from the sound alone; `ar`, `en`: (text, score),
    score 0 = certain, lower = less sure. Measured on 688 short Arabic, English and accented clips:
    the sound alone picked the wrong language in 121, this rule in 33."""
    if bool(ar[0]) != bool(en[0]):
        return not ar[0]
    if not ar[0]:                    # a quiet start: only the sound can tell
        return p > 0.5
    q = min(max(p, 0.0001), 0.9999)
    return 0.15 * math.log(q / (1 - q)) + (en[1] - ar[1]) + 0.25 > 0


def drop_trailing_dots(text):
    """The model ends with "..." when it thinks the speaker stopped mid-thought: nobody said that."""
    bare = text.rstrip(".…")
    return bare if "…" in text[len(bare):] or len(text) - len(bare) > 1 else text


class _Segment:
    def __init__(self, text):
        self.text = text
        self.no_speech_prob, self.avg_logprob, self.compression_ratio = 0.0, 0.0, 1.0


class TinyWhisper:
    """The parts of faster-whisper's WhisperModel the app uses."""
    LANGUAGES = ("ar", "en")         # both are loaded and warmed up
    auto_language = True             # picks Arabic or English itself

    def __init__(self, folder):
        self._detector, self._models = None, {}
        lib = self._lib = C.CDLL(os.path.join(folder, "libtinyasr.dylib"))
        for name, (result, args) in _SIGNATURES.items():
            f = getattr(lib, name)
            f.restype, f.argtypes = result, args
        vad, threads = os.path.join(folder, "silero_vad.onnx"), _fast_cores()
        for lang, name in FILES.items():
            err = C.create_string_buffer(512)
            model = lib.tinyasr_load_file(os.path.join(folder, name).encode(), vad.encode(), err, 512)
            if not model:
                raise RuntimeError(err.value.decode("utf-8", "replace") or f"can't load {name}")
            self._models[lang] = model
            lib.tinyasr_set_threads(model, threads)
        with open(os.path.join(folder, "tinylid.bin"), "rb") as f:
            data = f.read()
        self._detector = lib.tinylid_load(data, len(data))
        with open(vad, "rb") as f:
            data = f.read()
        if not self._detector or lib.tinylid_set_vad(self._detector, data, len(data)) != 0:
            raise RuntimeError("can't load the language detector")
        lib.tinylid_set_threads(self._detector, threads)
        n = lib.tinylid_num_languages(self._detector)
        self._codes = [lib.tinylid_language(self._detector, i).decode() for i in range(n)]

    def __del__(self):
        for model in getattr(self, "_models", {}).values():
            self._lib.tinyasr_free(model)
        if getattr(self, "_detector", None):
            self._lib.tinylid_free(self._detector)

    def transcribe(self, audio, language=None, words=(), **_):
        """(segments, None) like faster-whisper. `words`: names and terms to spell the user's way."""
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        words = list(words)
        if language not in FILES:
            language, p = self._detect(audio)
            if language is None:
                text = self._pick_by_writing(audio, words, p)
                return iter([_Segment(text)] if text else []), None
        text = self._write(audio, language, words)[0]
        return iter([_Segment(text)] if text else []), None

    def _detect(self, audio):
        """(language or None when it isn't clear, how likely English is), from the speech only."""
        lib, d = self._lib, self._detector
        speech = np.zeros(max(len(audio), 1), np.float32)
        n = lib.tinylid_speech(d, audio, len(audio), speech)
        if n < SAMPLE_RATE // 10:
            return None, 0.5                         # hardly any speech
        probs = np.zeros(len(self._codes), np.float32)
        only = np.zeros_like(probs)
        if (lib.tinylid_predict_parallel(d, speech, n, SAMPLE_RATE, 0, probs) != 0
                or lib.tinylid_restrict(d, probs, b"ar,en", only) != 0):
            return None, 0.5
        ar, en = float(only[self._codes.index("ar")]), float(only[self._codes.index("en")])
        p = en / (ar + en) if ar + en > 0 else 0.5
        if n < SAMPLE_RATE * 3 // 2:
            return None, p                           # short: never sure
        return ("en" if p > 0.995 else "ar" if p < 0.03 else None), p

    def _pick_by_writing(self, audio, words, p):
        """The sound alone mistakes short Gulf Arabic for English, and English with an Arabic accent
        for Arabic. So an unsure recording is written in both, and the surer writing wins.
        Compared without the user's words: those push both, and could turn Arabic into English."""
        head = audio[:HEAD]
        ar, en = self._write(head, "ar"), self._write(head, "en")
        english = prefer_english(p, ar, en)
        won = (en if english else ar)[0]
        if len(head) == len(audio) and (not words or not won):
            return won
        return self._write(audio, "en" if english else "ar", words)[0]

    def _write(self, audio, language, words=()):
        """(text, score) in one language."""
        lib, err = self._lib, C.create_string_buffer(512)
        f = lib.tinyasr_file_new(self._models[language], language.encode(), 0, err, 512)
        if not f:
            raise RuntimeError(err.value.decode("utf-8", "replace"))
        try:
            if words:                                # one per line; the newest are last
                lib.tinyasr_file_set_phrases(f, "\n".join(words[-MAX_WORDS:]).encode(), 0)
            lib.tinyasr_file_push(f, audio, len(audio))
            lib.tinyasr_file_finish(f)
            out = []
            while (piece := lib.tinyasr_file_next(f)) is not None:
                out += [w["text"] for w in json.loads(piece)]
            return drop_trailing_dots(" ".join(out)), lib.tinyasr_file_score(f, None)
        finally:
            lib.tinyasr_file_free(f)
