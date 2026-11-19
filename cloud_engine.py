"""
"Cloud" speech model: Groq's hosted Whisper large-v3-turbo (free tier), with a small 4-bit
turbo on the Mac as the backup when there's no internet, no key, or Groq refuses.

Nothing large stays in memory: the backup loads only when it's needed and is dropped again
after a few idle minutes. The API key lives in the macOS Keychain, never in a file.
"""

import io
import json
import subprocess
import time
import urllib.request
import uuid
import wave

import numpy as np

URL = "https://api.groq.com/openai/v1/audio/transcriptions"
MODEL = "whisper-large-v3-turbo"
TIMEOUT = 10                 # seconds before the backup takes over
BACKUP_IDLE = 300            # drop the backup after 5 idle minutes
SAMPLE_RATE = 16000
KEYCHAIN = ("Kalam", "groq")


def get_key():
    try:
        out = subprocess.run(["security", "find-generic-password", "-s", KEYCHAIN[0], "-a", KEYCHAIN[1], "-w"],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:
        return ""


def set_key(key):
    key = (key or "").strip()
    if not key:
        subprocess.run(["security", "delete-generic-password", "-s", KEYCHAIN[0], "-a", KEYCHAIN[1]],
                       capture_output=True)
        return
    subprocess.run(["security", "add-generic-password", "-U", "-s", KEYCHAIN[0], "-a", KEYCHAIN[1], "-w", key],
                   capture_output=True, check=True, timeout=5)


def wav_bytes(audio):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    return buf.getvalue()


def groq_transcribe(audio, key, language=None, prompt=None, timeout=TIMEOUT, model=MODEL, segments=False):
    """Text from Groq. With segments=True, returns the verbose segment list instead
    (each with no_speech_prob, avg_logprob, compression_ratio) so invented lines can be dropped."""
    fields = {"model": model, "temperature": "0", "response_format": "verbose_json" if segments else "json"}
    if language:
        fields["language"] = language
    if prompt:
        fields["prompt"] = prompt
    boundary = uuid.uuid4().hex
    body = io.BytesIO()
    for k, v in fields.items():
        body.write(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    body.write(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n'
               f'Content-Type: audio/wav\r\n\r\n'.encode())
    body.write(wav_bytes(audio))
    body.write(f"\r\n--{boundary}--\r\n".encode())
    req = urllib.request.Request(URL, data=body.getvalue(), method="POST", headers={
        "Authorization": f"Bearer {key}", "Content-Type": f"multipart/form-data; boundary={boundary}",
        "User-Agent": "Kalam"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode())
    return (data.get("segments") or []) if segments else data.get("text", "").strip()


class _Segment:
    def __init__(self, text):
        self.text = text
        self.no_speech_prob, self.avg_logprob, self.compression_ratio = 0.0, 0.0, 1.0


class CloudWhisper:
    LANGUAGES = ()               # nothing to warm up
    auto_language = True         # Groq picks Arabic or English itself

    def __init__(self, backup_path, key_fn=get_key):
        self.backup_path = backup_path
        self.key_fn = key_fn
        self._key = None
        self.backup = None
        self._backup_used = 0
        self.last_error = None

    def reload_key(self):
        self._key = None

    def _get_key(self):
        if self._key is None:
            self._key = self.key_fn() or ""
        return self._key

    def transcribe(self, audio, language=None, initial_prompt=None, vad_filter=True,
                   vad_parameters=None, **_):
        from mlx_engine import speech_only
        if vad_filter:
            audio = speech_only(audio, (vad_parameters or {}).get("min_silence_duration_ms", 300))
        if len(audio) < SAMPLE_RATE // 10:
            return iter(()), None
        key = self._get_key()
        if key:
            try:
                text = groq_transcribe(audio, key, language, initial_prompt)
                self.last_error = None
                return iter([_Segment(text)] if text else []), None
            except Exception as e:
                self.last_error = str(e)
                print(f"cloud failed, using the offline backup: {e}", flush=True)
        return self._backup_transcribe(audio, language, initial_prompt)

    def _backup_transcribe(self, audio, language, prompt):
        import mlx_engine
        if self.backup is None:
            self.backup = mlx_engine.MlxWhisper(self.backup_path)
        self._backup_used = time.time()
        if language is None:
            from speed import pick_language
            try:
                language = pick_language(self.backup.detect_language(audio)[2])
            except ValueError:
                return iter(()), None
        return self.backup.transcribe(audio, language=language, initial_prompt=prompt, vad_filter=False)

    def idle(self):
        """Called now and then while idle: drop the backup after a few unused minutes."""
        if self.backup is not None and time.time() - self._backup_used > BACKUP_IDLE:
            self.backup = None
            import gc
            gc.collect()
            try:
                import mlx.core as mx
                mx.clear_cache()
            except Exception:
                pass
