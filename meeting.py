"""
Meeting notes: records your mic ("Me") and the call's sound ("Them") separately, cuts each
into ~15-30 s pieces at pauses, transcribes them on Groq while the meeting runs, and writes
the summary in parts as it goes, so the notes are ready a few seconds after you stop.

Nothing large stays in memory: audio is dropped as soon as a piece is transcribed. When Groq
can't be reached (or "Keep meetings on this Mac" is on) pieces are transcribed by the small
offline model, and the summary is skipped.

No AppKit here: the call-sound source is passed in (macos.SystemAudioCapture).
"""

import json
import queue
import re
import threading
import time
import urllib.error
import urllib.request

import numpy as np

SAMPLE_RATE = 16000
SYSTEM_RATE = 48000
CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
TRANSCRIBE_MODEL = "whisper-large-v3"            # the full model: most accurate for Arabic
SUMMARY_MODELS = ("openai/gpt-oss-120b", "qwen/qwen3.8-27b")
PART_CHARS = 9000            # transcript per summary part (fits the free 8,000 tokens a minute)
MAX_MEETING = 3 * 3600       # stop by itself after 3 hours


# ─── Audio ───────────────────────────────────────────────────────────────────

class SystemAudioConverter:
    """ScreenCaptureKit delivers planar float32 at 48 kHz (usually stereo): make it 16 kHz mono."""

    def __init__(self, rate=SYSTEM_RATE, target=SAMPLE_RATE):
        self.step = max(1, int(round(rate / target)))
        self._carry = np.zeros(0, dtype=np.float32)

    def convert(self, data, frames):
        data = np.asarray(data, dtype=np.float32).reshape(-1)
        if frames <= 0 or len(data) < frames:
            return np.zeros(0, dtype=np.float32)
        channels = max(1, len(data) // frames)
        mono = data[:frames * channels].reshape(channels, frames).mean(axis=0)
        mono = np.concatenate([self._carry, mono])
        usable = len(mono) - len(mono) % self.step
        self._carry = mono[usable:]
        return mono[:usable].reshape(-1, self.step).mean(axis=1).astype(np.float32)


class Chunker:
    """Collects audio and cuts it into pieces at the first pause after min_secs, or at the
    quietest moment before max_secs if nobody pauses."""

    FRAME = 1600                 # 0.1 s

    def __init__(self, sr=SAMPLE_RATE, min_secs=15.0, max_secs=30.0, pause_secs=0.6, quiet_rms=0.006):
        self.sr, self.quiet_rms = sr, quiet_rms
        self.min_n, self.max_n = int(min_secs * sr), int(max_secs * sr)
        self.pause_frames = max(1, int(pause_secs * sr / self.FRAME))
        self._buf, self._n, self._start = [], 0, 0

    def _rms(self, audio):
        n = len(audio) // self.FRAME
        if n == 0:
            return np.zeros(0)
        return np.sqrt(np.mean(audio[:n * self.FRAME].reshape(n, self.FRAME) ** 2, axis=1))

    def feed(self, samples):
        """Add samples; returns [(start_secs, audio), ...] pieces that are ready."""
        self._buf.append(np.asarray(samples, dtype=np.float32).reshape(-1))
        self._n += len(self._buf[-1])
        out = []
        while self._n >= self.min_n:
            audio = np.concatenate(self._buf)
            rms = self._rms(audio)
            cut, run = None, 0
            for i, q in enumerate(rms < self.quiet_rms):
                run = run + 1 if q else 0
                if run >= self.pause_frames and (i + 1) * self.FRAME >= self.min_n:
                    cut = (i + 1) * self.FRAME
                    break
            if cut is None and len(audio) >= self.max_n:
                lo, hi = self.min_n // self.FRAME, self.max_n // self.FRAME
                cut = (lo + int(np.argmin(rms[lo:hi]))) * self.FRAME if hi > lo else self.max_n
            if cut is None:
                self._buf, self._n = [audio], len(audio)
                break
            out.append((self._start / self.sr, audio[:cut]))
            self._start += cut
            rest = audio[cut:]
            self._buf, self._n = [rest], len(rest)
        return out

    def flush(self):
        if self._n == 0:
            return None
        audio = np.concatenate(self._buf)
        piece = (self._start / self.sr, audio)
        self._start += len(audio)
        self._buf, self._n = [], 0
        return piece

    def is_silent(self, audio):
        rms = self._rms(audio)
        return rms.size == 0 or float(rms.max()) < self.quiet_rms


# ─── Text ────────────────────────────────────────────────────────────────────

_SENTENCE = re.compile(r"(?<=[.!?؟])\s+")
# What Whisper invents over silence or music, in both languages.
_INVENTED = {"thank you.", "thanks for watching.", "thank you for watching.", "you", ".",
             "شكرا.", "شكراً.", "شكرا لكم.", "اشتركوا في القناة", "ترجمة نانسي قنقر", "شكرا للمشاهدة."}


def clean_segments(segments):
    """Keep what was really said from Groq's verbose segments: drop silence, invented lines
    and repeats."""
    kept = []
    for s in segments:
        text = (s.get("text") or "").strip()
        if not text or text.casefold() in _INVENTED:
            continue
        if s.get("no_speech_prob", 0) > 0.6 and s.get("avg_logprob", 0) < -0.5:
            continue
        if s.get("compression_ratio", 1) > 2.4 or s.get("avg_logprob", 0) < -1.2:
            continue
        kept.append(text)
    out = []
    for sentence in _SENTENCE.split(" ".join(kept)):
        sentence = sentence.strip()
        if sentence and (not out or sentence.casefold() != out[-1].casefold()):
            out.append(sentence)
    return " ".join(out)


_WORD = re.compile(r"\w+", re.UNICODE)


def drop_echo(lines, window=45.0, share=0.6):
    """Without headphones the mic also hears the call: drop "Me" lines that are mostly
    the same words as what "Them" said at about the same time."""
    them = [l for l in lines if l.get("who") == "Them"]
    if not them:
        return list(lines)
    out = []
    for l in lines:
        if l.get("who") == "Me":
            words = [w.casefold() for w in _WORD.findall(l["text"])]
            if words:
                near = set()
                for o in them:
                    if abs(o["t"] - l["t"]) <= window:
                        near.update(w.casefold() for w in _WORD.findall(o["text"]))
                if sum(w in near for w in words) / len(words) >= share:
                    continue
        out.append(l)
    return out


def clock(secs):
    secs = int(secs)
    return f"{secs // 3600}:{secs % 3600 // 60:02d}:{secs % 60:02d}" if secs >= 3600 else f"{secs // 60:02d}:{secs % 60:02d}"


def transcript_text(lines):
    return "\n".join(f"[{clock(l['t'])}] {l.get('who', '')}: {l['text']}" for l in lines)


# ─── Summary ─────────────────────────────────────────────────────────────────

PART_PROMPT = """You take meeting notes. Below is part {n} of a meeting transcript. "Me" is the person taking the notes; "Them" is everyone else on the call.
Always call the note taker "Me" (in Arabic: "أنا"), never by a role. Write short, accurate notes of this part only: the points discussed, any decisions, and any tasks (who does what, and by when if said). Keep names, numbers, dates and brand names exactly as spoken. Do not invent anything. Write the notes in the language most of this part is spoken in (Arabic or English); keep English terms in English inside Arabic.

Transcript:
{text}"""

FINAL_PROMPT = """You take meeting notes. Below are notes taken during one meeting, part by part, in order. "Me" is the person taking the notes; "Them" is everyone else.
Always call the note taker "Me" (in Arabic: "أنا"), never by a role. Combine them into the final meeting notes, in the language most of the meeting was in (Arabic or English), in exactly this shape:

## Summary
(3 to 6 sentences)

## Decisions
- ...

## Action items
- [ ] who: what (by when, if said)

## Key points
- ...

Write "None" under a heading with nothing in it. Keep names, numbers, dates and brand names exactly as given. Do not add anything that isn't in the notes. No other text.

Notes:
{text}"""


def chat(key, prompt, models=SUMMARY_MODELS, max_tokens=1500, tries=6, timeout=90):
    """One Groq chat reply. Waits and retries when the free per-minute limit is reached."""
    last = None
    for attempt in range(tries):
        model = models[min(attempt // 3, len(models) - 1)]
        body = json.dumps({"model": model, "temperature": 0.2, "max_completion_tokens": max_tokens,
                           "messages": [{"role": "user", "content": prompt}]}).encode()
        req = urllib.request.Request(CHAT_URL, data=body, method="POST", headers={
            "Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "Kalam"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                msg = json.loads(r.read().decode())["choices"][0]["message"]
                return (msg.get("content") or "").strip()
        except urllib.error.HTTPError as e:
            last = e
            if e.code in (429, 503, 500, 502):
                wait = float(e.headers.get("retry-after") or 10)
                time.sleep(min(max(wait, 2), 65))
                continue
            raise
        except Exception as e:
            last = e
            time.sleep(3)
    raise RuntimeError(f"summary failed: {last}")


class Summarizer:
    """Writes notes for each ~9,000 characters of transcript while the meeting runs,
    then joins them at the end."""

    def __init__(self, key, chat_fn=chat):
        self.key, self.chat = key, chat_fn
        self.parts = []           # notes per part
        self.done_upto = 0        # transcript lines already summarized
        self.error = None

    def maybe_summarize(self, lines, final=False):
        """Summarize the next part when enough new transcript has come in (or all of it at the end)."""
        while self.done_upto < len(lines):
            new = lines[self.done_upto:]
            text, n = "", 0
            for l in new:
                line = f"[{clock(l['t'])}] {l.get('who', '')}: {l['text']}\n"
                if text and len(text) + len(line) > PART_CHARS:
                    break
                text += line
                n += 1
            if len(text) < PART_CHARS * 0.8 and not final:
                return
            try:
                self.parts.append(self.chat(self.key, PART_PROMPT.format(n=len(self.parts) + 1, text=text)))
            except Exception as e:
                self.error = str(e)
                return
            self.done_upto += n

    def final(self, lines):
        self.maybe_summarize(lines, final=True)
        if not self.parts:
            return ""
        notes = "\n\n".join(f"Part {i + 1}:\n{p}" for i, p in enumerate(self.parts))
        try:
            return self.chat(self.key, FINAL_PROMPT.format(text=notes), max_tokens=2500)
        except Exception as e:
            self.error = str(e)
            return "## Notes by part\n\n" + notes


# ─── Session ─────────────────────────────────────────────────────────────────

class MeetingSession:
    """One recording. transcribe(audio, prompt) -> text and the callbacks are passed in.

    on_line(line)      a transcript line {"t", "who", "text"} is ready
    on_done(summary)   finished; summary is "" when it couldn't be written
    """

    def __init__(self, transcribe, on_line, on_done, summarizer=None, fix=lambda t: t,
                 prompt="", open_mic=None):
        self.transcribe, self.on_line, self.on_done = transcribe, on_line, on_done
        self.summarizer, self.fix, self.prompt = summarizer, fix, prompt
        self.open_mic = open_mic
        self.lines = []
        self.started = None
        self.running = False
        self._q = queue.Queue()
        self._chunkers = {"Me": Chunker(), "Them": Chunker()}
        self._lock = threading.Lock()
        self._last = {"Me": "", "Them": ""}
        self.system_ok = None
        self.level = 0.0

    def elapsed(self):
        return time.time() - self.started if self.started else 0.0

    def start(self):
        self.started, self.running = time.time(), True
        threading.Thread(target=self._mic_loop, daemon=True, name="meeting-mic").start()
        threading.Thread(target=self._work_loop, daemon=True, name="meeting-work").start()

    def push(self, who, samples):
        """Audio for one side (the mic thread for "Me", the capture callback for "Them")."""
        if not self.running:
            return
        if who == "Them":
            self.system_ok = True
        with self._lock:
            pieces = self._chunkers[who].feed(samples)
        for start, audio in pieces:
            self._q.put((who, start, audio))

    def _mic_loop(self):
        import sounddevice as sd
        try:
            with sd.InputStream(device=self.open_mic() if self.open_mic else None, samplerate=SAMPLE_RATE,
                                channels=1, dtype="float32", blocksize=1600) as stream:
                while self.running:
                    data, _ = stream.read(1600)
                    self.level = float(np.sqrt(np.mean(data ** 2)))
                    self.push("Me", data[:, 0].copy())
                    if self.elapsed() > MAX_MEETING:
                        threading.Thread(target=self.stop, daemon=True).start()
                        break
        except Exception as e:
            print(f"meeting mic: {e}", flush=True)

    def stop(self):
        """Stop recording, finish the transcript and the summary (blocks; run off the main thread)."""
        if not self.running:
            return
        self.running = False
        time.sleep(0.3)                      # let the mic thread finish its last block
        with self._lock:
            for who, ch in self._chunkers.items():
                piece = ch.flush()
                if piece is not None:
                    self._q.put((who, piece[0], piece[1]))
        self._q.put(None)

    def _work_loop(self):
        while True:
            item = self._q.get()
            if item is None:
                break
            who, start, audio = item
            if self._chunkers[who].is_silent(audio):
                continue
            # The previous line from the same side helps Whisper continue names and spelling.
            prompt = (self.prompt + " " + self._last[who][-200:]).strip()
            try:
                text = self.transcribe(audio, prompt)
            except Exception as e:
                print(f"meeting piece failed: {e}", flush=True)
                continue
            text = self.fix(text.strip()) if text else ""
            if not text:
                continue
            self._last[who] = text
            line = {"t": round(start, 1), "who": who, "text": text}
            self.lines.append(line)
            self.lines.sort(key=lambda l: l["t"])
            self.on_line(line)
            if self.summarizer is not None:
                self.summarizer.maybe_summarize(self.lines)
        self.lines = drop_echo(self.lines)
        summary = ""
        if self.summarizer is not None and self.lines:
            summary = self.summarizer.final(self.lines)
        self.on_done(summary)
