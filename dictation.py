#!/usr/bin/env python3
"""
Kalam — macOS
Hold RIGHT OPTION (⌥) to record, release to transcribe and type.
"""

import json
import os
import re
import subprocess
import threading
import time

import numpy as np
import sounddevice as sd
from pynput import keyboard

import arabic
import learn
from speed import DECODE, pick_language, whisper_language
import models
import i18n
import system

try:
    import rumps
    HAS_RUMPS = True
except ImportError:
    HAS_RUMPS = False

# ─── Paths ───────────────────────────────────────────────────────────────────

import sys

FROZEN = getattr(sys, "frozen", False)   # True inside the packaged .app
APP_NAME = "Kalam"           # separate app and data folder, so it can sit beside the original Dictation
PREVIOUS_DATA = ("Dictation 2", "Dictation")   # data folders of earlier builds, newest first


def _copy_from_original(app_dir, support=None):
    """First launch: copy (never move) everything from the newest earlier build's data
    folder, so notes, settings, history and the voice test carry over."""
    import shutil
    if os.path.isdir(app_dir):
        return
    support = support or os.path.expanduser("~/Library/Application Support")
    for name in PREVIOUS_DATA:
        old = os.path.join(support, name)
        if not os.path.isdir(old):
            continue
        try:
            shutil.copytree(old, app_dir, ignore=shutil.ignore_patterns("*.log", "*.tmp"))
        except OSError:
            os.makedirs(app_dir, exist_ok=True)
        return


if FROZEN:
    # Bundle is read-only; user-editable files live in Application Support.
    APP_DIR = os.path.expanduser(f"~/Library/Application Support/{APP_NAME}")
    _copy_from_original(APP_DIR)
    os.makedirs(APP_DIR, exist_ok=True)
    RES_DIR = sys._MEIPASS
    # No terminal in the packaged app: send output to a log file.
    sys.stdout = sys.stderr = open(os.path.join(APP_DIR, "dictation.log"), "a", buffering=1)
else:
    APP_DIR = os.path.dirname(os.path.abspath(__file__))
    RES_DIR = APP_DIR
SNIPPETS_FILE = os.path.join(APP_DIR, "snippets.json")
DICT_FILE     = os.path.join(APP_DIR, "dictionary.txt")
HISTORY_FILE  = os.path.join(APP_DIR, "history.json")
SETTINGS_FILE = os.path.join(APP_DIR, "settings.json")
NOTES_DIR     = os.path.join(APP_DIR, "notes")
VOICE_TEST_DIR = os.path.join(APP_DIR, "voice_test")
MODEL_PATH    = os.path.join(RES_DIR, "tinyasr")   # the built-in model
MODELS_DIR    = os.path.join(APP_DIR, "models")
WEB_HTML      = os.path.join(RES_DIR, "web", "index.html")
STRINGS_JS    = os.path.join(RES_DIR, "web", "strings.js")

# ─── Config ──────────────────────────────────────────────────────────────────

SAMPLE_RATE  = 16000
HOTKEY       = keyboard.Key.alt_r   # fallback outside macOS; on a Mac the key is set in Settings
LANGUAGE     = None                 # None = auto-detect (supports 100+ languages)
MIN_DURATION = 0.3
KEEP_WARM_EVERY = 30             # seconds between idle touches of the model
RESTORE_AFTER = 2.0              # seconds before the old clipboard comes back
AFTER_PASTE = None               # set by the app: start watching for corrections
KEEP_ON_CLIPBOARD = False        # setting: leave the transcription on the clipboard after pasting
TYPING_DELAY = 0.03               # transcription already takes longer than the key release

ICON_IDLE         = "🎤"
ICON_LOADING      = "⏳"
ICON_RECORDING    = "🔴"
ICON_TRANSCRIBING = "⚙️"
ICON_ERROR        = "❌"

FILLER_WORDS = {
    "um", "uh", "umm", "uhh", "hmm", "mhm", "hm",
    "like", "basically", "literally", "actually",
    "you know", "i mean", "sort of", "kind of",
    "right", "okay so", "so yeah", "you see",
}

# ─── Helpers ─────────────────────────────────────────────────────────────────

def _best_input_device():
    devices = sd.query_devices()
    for i, d in enumerate(devices):
        if d["max_input_channels"] > 0:
            if any(k in d["name"].lower() for k in ("built-in", "macbook", "internal")):
                return i
    for i, d in enumerate(devices):
        if d["max_input_channels"] > 0:
            return i
    return None


def _load_snippets() -> dict:
    if not os.path.exists(SNIPPETS_FILE):
        defaults = {"my email": "your@email.com", "sign off": "Best regards,\n"}
        with open(SNIPPETS_FILE, "w") as f:
            json.dump(defaults, f, indent=2)
        return defaults
    with open(SNIPPETS_FILE) as f:
        return json.load(f)


def _load_dictionary() -> list:
    if not os.path.exists(DICT_FILE):
        with open(DICT_FILE, "w") as f:
            f.write("# Add custom words below, one per line\n")
        return []
    with open(DICT_FILE) as f:
        return [l.strip() for l in f if l.strip() and not l.startswith("#")]


# Backtrack ("scratch that") — modelled on Wispr Flow's phrase list.
# Hard phrases discard the sentence/clause spoken before them.
# Soft phrases ("no wait") swap the last few words for what follows.
# "actually" / "i mean" are left out: too common in normal speech without an LLM.
BACKTRACK_HARD = ["scratch that", "never mind", "nevermind", "forget that",
                  "cancel that", "strike that", "delete that"] + arabic.BACKTRACK_HARD
BACKTRACK_SOFT = ["no wait", "wait no", "sorry i meant", "i meant"] + arabic.BACKTRACK_SOFT


def _apply_backtrack(text: str) -> str:
    hard = "|".join(re.escape(p) for p in BACKTRACK_HARD)
    soft = "|".join(re.escape(p) for p in BACKTRACK_SOFT)
    # Arabic text often has a space before punctuation ("٣ ، لا لحظة ،"), so allow it on both sides.
    pattern = re.compile(rf"\s*[,.;!?،؛؟]?\s*\b(?:(?P<hard>{hard})|(?P<soft>{soft}))\b\s*[,.;!?،؛؟]?\s*",
                         re.IGNORECASE)
    while (m := pattern.search(text)):
        before = text[:m.start()].rstrip(" ,;،؛")
        after = text[m.end():].lstrip(" ,;،؛")
        if m.group("hard"):
            # Drop back to the previous sentence boundary.
            cut = max(before.rfind(c) for c in arabic.SENTENCE_END)
            before = before[:cut + 1] if cut >= 0 else ""
        else:
            # Replace as many trailing words as the correction's first clause has (max 3).
            clause = re.split(r"[,;!?،؛؟]|\.\s", after, maxsplit=1)[0].split()
            words = before.split()
            nums = [i for i, w in enumerate(words) if re.match(r"[\d$£€]", w)]
            k = next((i for i, w in enumerate(clause[:3]) if re.match(r"[\d$£€]", w)), None)
            if k is not None and nums and nums[-1] >= k and \
                    [w.casefold() for w in words[nums[-1] - k:nums[-1]]] == [w.casefold() for w in clause[:k]]:
                # Number correction: "3 p.m., no wait, 4 p.m." or "الساعة ٣، لا لحظة، الساعة ٤"
                # replaces from the last number (and the words repeated before it) on.
                before = " ".join(words[:nums[-1] - k])
            else:
                n = min(max(len(re.split(r"[,;!?،؛؟]|\.\s", after, maxsplit=1)[0].split()), 1), 3)
                before = " ".join(words[:-n]) if len(words) > n else ""
        text = f"{before} {after}".strip()
    return text


def _clean_text(text: str) -> str:
    text = _apply_backtrack(text)
    for phrase in sorted([fw for fw in FILLER_WORDS if " " in fw], key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(phrase)}\b[,]?\s*", "", text, flags=re.IGNORECASE)
    for word in [fw for fw in FILLER_WORDS if " " not in fw]:
        text = re.sub(rf"^{re.escape(word)}[,]?\s+", "", text, flags=re.IGNORECASE)
    text = arabic.remove_fillers(text)
    if text:
        text = text[0].upper() + text[1:]
    return arabic.normalize(text)            # Arabic punctuation, digits, diacritics; spacing


def _apply_snippets(text: str, snippets: dict) -> str:
    lower = text.lower().strip().rstrip(".")
    for trigger, expansion in snippets.items():
        if lower == trigger.lower():
            return expansion
    return text


def _clipboard_snapshot(pb):
    """Every item on the clipboard with every type (text, styled text, images, files),
    so what she copied comes back exactly, not only as plain text."""
    saved = []
    for item in pb.pasteboardItems() or []:
        parts = []
        for t in item.types() or []:
            data = item.dataForType_(t)
            if data is not None:
                parts.append((t, data))
        if parts:
            saved.append(parts)
    return saved


def _clipboard_put_back(pb, saved):
    from AppKit import NSPasteboardItem
    pb.clearContents()
    items = []
    for parts in saved:
        item = NSPasteboardItem.alloc().init()
        for t, data in parts:
            item.setData_forType_(data, t)
        items.append(item)
    if items:
        pb.writeObjects_(items)


TYPE_CHUNK = 16                  # characters per key event (macOS takes up to 20 UTF-16 units)
TYPE_GAP = 0.006                 # seconds between key events so slow apps don't drop any


def _insert_on_main(text: str):
    """Type the words straight into the focused field as Unicode key events. The clipboard is
    never touched, so what she copied before stays there the whole time."""
    import Quartz
    src = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStateHIDSystemState)
    chunk = ""
    chunks = []
    for ch in text:                                  # never split an emoji (surrogate pair)
        if len((chunk + ch).encode("utf-16-le")) // 2 > TYPE_CHUNK:
            chunks.append(chunk)
            chunk = ""
        chunk += ch
    if chunk:
        chunks.append(chunk)
    for part in chunks:
        n = len(part.encode("utf-16-le")) // 2
        for down in (True, False):
            ev = Quartz.CGEventCreateKeyboardEvent(src, 0, down)
            Quartz.CGEventSetFlags(ev, 0)            # Right Option may still read as held
            Quartz.CGEventKeyboardSetUnicodeString(ev, n, part)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
        time.sleep(TYPE_GAP)
    if AFTER_PASTE is not None:
        AFTER_PASTE(text)


def _paste_on_main(text: str):
    """Clipboard + ⌘V, then restore the old clipboard. Must run on the main thread:
    macOS terminates apps that query keyboard/input-source APIs off the main queue."""
    from AppKit import NSPasteboard, NSPasteboardTypeString
    import Quartz
    pb = NSPasteboard.generalPasteboard()
    old = _clipboard_snapshot(pb)
    pb.clearContents()
    pb.setString_forType_(text, NSPasteboardTypeString)
    ours = pb.changeCount()
    src = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStateHIDSystemState)
    for down in (True, False):
        ev = Quartz.CGEventCreateKeyboardEvent(src, 9, down)          # 9 = "v"
        Quartz.CGEventSetFlags(ev, Quartz.kCGEventFlagMaskCommand)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)

    def restore():
        # Only if our text is still there (she didn't copy something new meanwhile). Restoring
        # after 0.6 s raced slow apps: they pasted the OLD text, hence the 2 s wait.
        # Compare the text, not only changeCount: other apps and the system can bump the count
        # without changing what's on the clipboard.
        # The setting "Keep transcription on the clipboard" (off by default) skips this.
        now = pb.changeCount()
        still_ours = now == ours or pb.stringForType_(NSPasteboardTypeString) == text
        print(f"clipboard: saved {len(old)} item(s), count {ours}->{now}, ours={still_ours}, "
              f"keep={KEEP_ON_CLIPBOARD}", flush=True)
        if KEEP_ON_CLIPBOARD or not still_ours:
            return
        try:
            _clipboard_put_back(pb, old)
        except Exception as e:
            print(f"clipboard restore failed: {e}", flush=True)
    # A plain timer thread, then back on the main thread in every run-loop mode: callLater only
    # fires in the default mode and can be skipped while a menu or window is busy.
    from PyObjCTools import AppHelper
    threading.Timer(RESTORE_AFTER, lambda: AppHelper.callAfter(restore)).start()
    if AFTER_PASTE is not None:
        AFTER_PASTE(text)


def _type_text(text: str):
    time.sleep(TYPING_DELAY)            # let the hotkey release settle
    from PyObjCTools import AppHelper
    # Line breaks go through the clipboard: typed as Return they would send a chat message.
    if KEEP_ON_CLIPBOARD or "\n" in text or "\r" in text:
        AppHelper.callAfter(_paste_on_main, text)
    else:
        AppHelper.callAfter(_insert_on_main, text)


# ─── Store (history, dictionary, snippets for the main window) ──────────────

class Store:
    """Persists dictation history and serves state to the main window."""

    def __init__(self, core):
        self.core = core
        self._lock = threading.Lock()
        try:
            with open(HISTORY_FILE) as f:
                self.history = json.load(f)
        except (OSError, ValueError):
            self.history = []

    def _save_history(self):
        with open(HISTORY_FILE, "w") as f:
            json.dump(self.history[-5000:], f)

    def add(self, text, seconds):
        with self._lock:
            self.history.append({"ts": time.time(), "text": text,
                                 "words": len(text.split()), "secs": round(seconds, 2)})
            self._save_history()

    def clear_history(self, start=None, end=None):
        """Remove history from start up to end (Unix times); with neither, remove it all."""
        with self._lock:
            if start is None and end is None:
                self.history = []
            else:
                lo = float("-inf") if start is None else start
                hi = float("inf") if end is None else end
                self.history = [e for e in self.history if not lo <= e["ts"] < hi]
            self._save_history()

    def save_dictionary(self, words):
        with open(DICT_FILE, "w") as f:
            f.write("# Add custom words below, one per line\n" + "\n".join(words) + "\n")
        self.core.reload_config()

    def save_snippets(self, snippets):
        with open(SNIPPETS_FILE, "w") as f:
            json.dump(snippets, f, indent=2, ensure_ascii=False)
        self.core.reload_config()

    def state(self):
        with self._lock:
            hist = list(self.history[-300:])
            words = sum(e["words"] for e in self.history)
            secs = sum(e["secs"] for e in self.history)
            days = {time.strftime("%Y-%m-%d", time.localtime(e["ts"])) for e in self.history}
        # Streak: consecutive days with dictation, ending today (or yesterday).
        streak, t = 0, time.time()
        if time.strftime("%Y-%m-%d", time.localtime(t)) not in days:
            t -= 86400
        while time.strftime("%Y-%m-%d", time.localtime(t)) in days:
            streak += 1
            t -= 86400
        return {"history": hist, "dictionary": self.core.dictionary, "snippets": self.core.snippets,
                "stats": {"words": words, "wpm": round(words / (secs / 60)) if secs > 1 else 0,
                          "streak": streak}}


# ─── Core ────────────────────────────────────────────────────────────────────

class DictationCore:
    def __init__(self, on_status_change=None):
        self.on_status_change = on_status_change or (lambda s, t: None)
        self.model     = None
        self.recording = False
        self._lock     = threading.Lock()
        self.model_lock = threading.Lock()          # loading and dictation never overlap
        self._cancel   = False
        self.snippets   = _load_snippets()
        self.dictionary = _load_dictionary()
        self.learner    = learn.Learner(APP_DIR, DICT_FILE)
        self.model_label = models.MODELS["tiny"][1]
        self.dialect_prompt = False                 # only the large model benefits from it
        self.on_level   = lambda rms: None          # live mic level for the pill
        self.on_result  = lambda text, secs: None   # finished dictation
        self.on_record_state = lambda recording: None   # sounds, mute, pause media
        self.language = lambda: LANGUAGE                 # Settings → System → Language

    def reload_config(self):
        self.snippets   = _load_snippets()
        self.dictionary = _load_dictionary()
        self.learner.reload()
        self.on_status_change(ICON_IDLE, "Config reloaded ✓")

    def load_model(self, path=None, label=None, engine="tiny", prompt=None):
        """Load (or swap to) a speech model: the built-in TinyASR on the processor, or MLX on the Mac's
        graphics chip. Dictation keeps using the old one until the new one is warmed up.
        Returns True on success."""
        self.on_status_change(ICON_LOADING, "Loading model… (first run may take a minute)")
        try:
            if engine == "cloud":
                import cloud_engine
                model = cloud_engine.CloudWhisper(path)
            elif engine == "mlx":
                import mlx_engine
                need_arabic = self.language() != "en"
                parts = list(path) if isinstance(path, (tuple, list)) else [path]
                if not need_arabic:
                    parts = parts[:1]
                mlx_engine.keep_resident(sum(mlx_engine.weights_size(p) for p in parts) + 1024 * 2**20)
                model = (mlx_engine.RoutedWhisper(*path, need_arabic=need_arabic)
                         if isinstance(path, (tuple, list)) else mlx_engine.MlxWhisper(path))
            else:
                import tiny_engine
                model = tiny_engine.TinyWhisper(path or MODEL_PATH)
            # Warm-up: the first transcription is much slower (memory allocation, caches),
            # so pay that cost now instead of on the first dictation.
            warm = (0.01 * np.random.default_rng(0).standard_normal(16000)).astype(np.float32)
            for lang in getattr(model, "LANGUAGES", ("en",)):
                list(model.transcribe(warm, language=lang, vad_filter=False, **DECODE)[0])
            with self.model_lock:
                self.model, self.model_label = model, label or models.MODELS["tiny"][1]
                self.dialect_prompt = engine == "mlx" if prompt is None else prompt
            self.on_status_change(ICON_IDLE, "Ready — hold ⌥ Right to dictate")
            return True
        except Exception as e:
            self.on_status_change(ICON_ERROR, f"Model load failed: {e}")
            return False

    def _language_for(self, audio):
        """The Language setting, or Arabic/English chosen from the audio (model_lock held)."""
        lang = self.language()
        if lang is None and getattr(self.model, "auto_language", False):
            return None                # the engine tells Arabic from English itself
        if lang is None:
            try:
                _, _, probs = self.model.detect_language(audio, vad_filter=True)
                lang = pick_language(probs)
            except Exception:          # no speech found: nothing will be transcribed anyway
                lang = "ar"
        return lang

    def start_recording(self):
        with self._lock:
            if self.recording or self.model is None:
                return
            self.recording = True
            self._cancel = False
        self.on_record_state(True)
        self.on_status_change(ICON_RECORDING, "Recording…")
        threading.Thread(target=self._record_loop, daemon=True).start()
        threading.Thread(target=self._wake_model, daemon=True).start()

    def _wake_model(self):
        """While the user talks, bring the model's weights back into memory if macOS
        swapped them out, so transcription starts right away when the key is released."""
        model = self.model
        if hasattr(model, "touch"):
            with self.model_lock:
                try:
                    t = time.time()
                    model.touch()
                    if time.time() - t > 0.5:
                        print(f"model woke up in {time.time() - t:.1f}s", flush=True)
                except Exception as e:
                    print(f"wake model: {e}", flush=True)

    def keep_warm(self):
        """Idle: read the weights once so macOS never treats them as unused and swaps them
        out (about 20 ms of GPU work). Skipped while recording or transcribing."""
        if hasattr(self.model, "idle"):
            self.model.idle()          # Cloud: unload the offline backup when unused
        if self.recording or not hasattr(self.model, "touch"):
            return
        if self.model_lock.acquire(blocking=False):
            try:
                t = time.time()
                self.model.touch()
                if time.time() - t > 0.5:
                    print(f"{time.strftime('%H:%M:%S')} kept warm: weights came back in {time.time() - t:.1f}s", flush=True)
            except Exception as e:
                print(f"keep warm: {e}", flush=True)
            finally:
                self.model_lock.release()

    def set_arabic(self, need):
        """Language setting changed: load or drop the Arabic dialect model."""
        model = self.model
        if hasattr(model, "need_arabic"):
            with self.model_lock:
                model.need_arabic(need)

    def stop_recording(self):
        with self._lock:
            self.recording = False

    def cancel_recording(self):
        """Stop without transcribing (e.g. the hotkey was part of another shortcut)."""
        with self._lock:
            self._cancel = True
            self.recording = False

    def _record_loop(self):
        frames, device = [], _best_input_device()
        try:
            with sd.InputStream(device=device, samplerate=SAMPLE_RATE,
                                channels=1, dtype="float32", blocksize=1024) as stream:
                while self.recording:
                    data, _ = stream.read(1024)
                    frames.append(data.copy())
                    self.on_level(float(np.sqrt(np.mean(data ** 2))))
        except Exception as e:
            self.on_record_state(False)
            self.on_status_change(ICON_ERROR, f"Mic error: {e}")
            return
        self.on_record_state(False)

        if not frames or self._cancel:
            self.on_status_change(ICON_IDLE, "Ready — hold ⌥ Right to dictate")
            return

        audio = np.concatenate(frames, axis=0).flatten()
        if len(audio) / SAMPLE_RATE < MIN_DURATION:
            self.on_status_change(ICON_IDLE, "Ready — hold ⌥ Right to dictate")
            return

        self._transcribe(audio)

    def transcribe_raw(self, audio):
        """Speech → text exactly as dictation hears it, before clean-up (also used by the voice test)."""
        with self.model_lock:      # segments is lazy: consume it while holding the lock
            lang = self._language_for(audio)
            words = learn.prompt_words(self.dictionary)
            segments, _ = self.model.transcribe(
                audio, language=lang, words=words,          # TinyASR takes the words, Whisper a prompt
                initial_prompt=arabic.initial_prompt(lang, words, self.dialect_prompt),
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=300),
                **DECODE,
            )
            text = " ".join(s.text for s in segments).strip()
            try:
                import mlx.core as mx
                mx.clear_cache()           # give back scratch memory so only the weights stay
            except Exception:
                pass
            return text

    def _transcribe(self, audio):
        self._secs = len(audio) / SAMPLE_RATE
        self.on_status_change(ICON_TRANSCRIBING, "Transcribing…")
        try:
            t = time.time()
            text = _clean_text(self.transcribe_raw(audio))
            text = self.learner.apply(text)          # your learned fixes ("Hexfield" → "Higgsfield")
            text = _apply_snippets(text, self.snippets)
            print(f"{time.strftime('%H:%M:%S')} {self._secs:.1f}s audio → text in {time.time() - t:.2f}s", flush=True)
            if text:
                self.on_result(text, self._secs)   # save first: history is the backup if pasting fails
                _type_text(text)
                self.on_status_change(ICON_IDLE, f"✓ {text[:50]}{'…' if len(text)>50 else ''}")
            else:
                self.on_status_change(ICON_IDLE, "Ready — hold ⌥ Right to dictate")
        except Exception as e:
            self.on_status_change(ICON_ERROR, f"Error: {e}")


# ─── Hotkey ──────────────────────────────────────────────────────────────────

class HotkeyListener:
    """Hold-to-talk on the key chosen in Settings (Right Option by default).

    On macOS every key event passes through _intercept, so any key works: a modifier
    (Right ⌥, Right ⌘, Fn…) is watched through "flags changed" events and left alone,
    while an ordinary key (F5, a letter…) is swallowed so it doesn't also type."""

    def __init__(self, core, keycode=None):
        self.core, self._held = core, False
        self.keycode = keycode or (lambda: system.DEFAULT_DICTATION_KEY)
        self.paused = False             # True while Settings is recording a new key

    def restart(self):
        if getattr(self, "_listener", None) is not None:
            self._listener.stop()
        self._held = False
        self.start()

    def start(self):
        if sys.platform == "darwin":
            self._listener = keyboard.Listener(darwin_intercept=self._intercept)
        else:
            self._listener = keyboard.Listener(on_press=self._on_press, on_release=self._on_release)
        self._listener.daemon = True
        self._listener.start()

    def _intercept(self, event_type, event):
        import Quartz
        try:
            kind = {Quartz.kCGEventKeyDown: "down", Quartz.kCGEventKeyUp: "up",
                    Quartz.kCGEventFlagsChanged: "flags"}.get(event_type)
            if kind is None:
                return event
            code = Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode)
            repeat = kind == "down" and bool(Quartz.CGEventGetIntegerValueField(
                event, Quartz.kCGKeyboardEventAutorepeat))
            swallow = self.on_key_event(kind, code, Quartz.CGEventGetFlags(event), repeat)
            return None if swallow else event
        except Exception as e:
            print(f"Hotkey error: {e}", flush=True)
            return event

    def on_key_event(self, kind, code, flags=0, repeat=False):
        """Start/stop dictation for one key event. Returns True if the event should be swallowed."""
        if self.paused:
            return False
        target = self.keycode()
        if system.is_modifier(target):
            if kind == "flags" and code == target:
                down = bool(flags & system.MODIFIER_DOWN_MASK[target])
                if down and not self._held:
                    self._held = True
                    self.core.start_recording()
                elif not down and self._held:
                    self._held = False
                    self.core.stop_recording()
            elif kind == "down" and self._held:
                # The key was held for a shortcut (like ⌘C), not to talk.
                self._held = False
                self.core.cancel_recording()
            return False
        if code != target or kind == "flags":
            return False
        if kind == "down" and not repeat and not self._held:
            self._held = True
            self.core.start_recording()
        elif kind == "up" and self._held:
            self._held = False
            self.core.stop_recording()
        return True

    def _on_press(self, key):          # other platforms: Right Option only
        if key == HOTKEY and not self._held:
            self._held = True
            self.core.start_recording()

    def _on_release(self, key):
        if key == HOTKEY and self._held:
            self._held = False
            self.core.stop_recording()


# ─── Menu Bar ────────────────────────────────────────────────────────────────

if HAS_RUMPS:
    import objc
    import ui
    import macos
    from notes import NotesStore
    import voicetest
    from settings import Settings, options as setting_options

    class MenuBarApp(rumps.App):
        def __init__(self):
            super().__init__("Kalam", title=None, quit_button=None)
            self.settings = Settings(SETTINGS_FILE)
            try:
                i18n.load(STRINGS_JS)
            except OSError:
                pass                              # menus fall back to their English keys
            self.notes = NotesStore(NOTES_DIR)
            self.voicetest = voicetest.VoiceTestStore(VOICE_TEST_DIR)
            self.phrase_rec = voicetest.PhraseRecorder(device=_best_input_device)
            self._vt_progress = None              # {"done", "total"} while the voice test runs
            self.notes.recover_interrupted()
            self._status = rumps.MenuItem("Loading model…")
            # Items keep their English names as menu keys; _apply_language sets what's shown.
            self._open_item = rumps.MenuItem("Open Kalam", callback=lambda _: self._open_window())
            self._new_item = rumps.MenuItem("New Note", callback=lambda _: self._new_note())
            self._meet_item = rumps.MenuItem("Start Meeting Notes", callback=lambda _: self._toggle_meeting())
            self._meeting = None
            self._copy_item = rumps.MenuItem("Copy Last Transcription", callback=lambda _: self._copy_last())
            self._quit_item = rumps.MenuItem("Quit", callback=lambda _: self._quit())
            self.menu = [
                self._open_item,
                self._new_item,
                self._meet_item,
                self._copy_item,
                None,
                self._status,
                None,
                self._quit_item,
            ]
            self._ax_item = None
            self._pill = self._window = self._notepad = self._toast = None
            self._error_mark = None
            self._title_text = None
            self._apply_status(ICON_LOADING, "Loading model…")
            self.core   = DictationCore(on_status_change=self._set_status)
            self.store  = Store(self.core)
            self.core.on_level  = self._on_level
            self.core.on_result = self._on_result
            self.core.on_record_state = self._on_record_state
            self.core.language = lambda: whisper_language(self.settings["dictation_language"])
            self.models = models.ModelStore(MODELS_DIR, builtin_path=MODEL_PATH)
            self._model_loading = None
            self.ducker = macos.AudioDucker()

            self._shown_errors = set()
            self._ticks = 0

            import edits
            self._to_learn = []
            self._cloud_key_set = None
            self.watcher = edits.EditWatcher(self.core.learner, self._ask_to_learn)
            global AFTER_PASTE
            # Only watch for hand fixes when the "Learn this word?" popup is on (off by default).
            AFTER_PASTE = lambda t: self.watcher.watch(t) if self.settings["show_learn_popup"] else None

            self.hotkey = HotkeyListener(self.core, lambda: self.settings["dictation_key"])
            self._load_chosen_model()
            self.hotkey.start()
            ui.on_main(self._startup)
            self._ax_item = rumps.MenuItem("⚠️ Allow Accessibility…", callback=lambda _: self._open_ax())
            self._apply_language()
            self._ax_ok = None
            self._ax_timer = rumps.Timer(self._check_ax, 2)
            self._ax_timer.start()
            self._tick_timer = rumps.Timer(self._tick, 1)
            self._tick_timer.start()

        def _startup(self):
            ui.install_edit_menu()
            self._install_reopen_handler()
            self._apply_settings(list(self.settings.all()), startup=True)
            self._open_window()                  # show the window once at launch

        def _install_reopen_handler(self):
            """Clicking the Dock icon (when shown) reopens the main window."""
            app = self

            def reopen(_delegate, _sender, _visible):
                app._open_window()
                return True
            try:
                objc.classAddMethods(rumps.rumps.NSApp, [objc.selector(
                    reopen, selector=b"applicationShouldHandleReopen:hasVisibleWindows:", signature=b"Z@:@Z")])
            except Exception as e:
                print(f"Dock reopen handler: {e}", flush=True)

        def _check_ax(self, _=None):
            # Without Accessibility the hotkey is silently ignored, so say so in the menu.
            from ApplicationServices import AXIsProcessTrusted
            ok = bool(AXIsProcessTrusted())
            if ok == self._ax_ok:
                return
            if self._ax_ok is None and not ok:
                from ApplicationServices import AXIsProcessTrustedWithOptions
                AXIsProcessTrustedWithOptions({"AXTrustedCheckOptionPrompt": True})
            self._ax_ok = ok
            print(f"Accessibility trusted: {ok}", flush=True)
            if ok:
                if "⚠️ Allow Accessibility…" in self.menu:
                    del self.menu["⚠️ Allow Accessibility…"]
                # The key listener only receives events if started after trust is granted.
                self.hotkey.restart()
            elif "⚠️ Allow Accessibility…" not in self.menu:
                self.menu.insert_before("Open Kalam", self._ax_item)

        def _open_ax(self):
            os.system('open "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"')

        # Menu-bar circle matching the app icon. Black PNGs are template images
        # (macOS tints them for light/dark); the red recording dot is not.
        _ICONS = {
            ICON_IDLE:         ("idle.png", True, None),
            ICON_LOADING:      ("busy.png", True, None),
            ICON_TRANSCRIBING: ("busy.png", True, None),
            ICON_RECORDING:    ("recording.png", False, None),
            ICON_ERROR:        ("busy.png", True, "!"),
        }

        def _t(self, name, **values):
            return i18n.tr(name, self.settings["ui_language"], **values)

        _STATUS_KEYS = {"Loading model…": "app.loading", "Loading model… (first run may take a minute)": "app.loading",
                        "Ready — hold ⌥ Right to dictate": "app.ready", "Recording…": "app.recording",
                        "Transcribing…": "app.transcribing"}

        def _apply_language(self):
            """Menu bar menu in the chosen language (the window follows the same setting)."""
            self._open_item.title = self._t("app.open")
            self._new_item.title = self._t("app.newNote")
            self._meet_item.title = self._t(self._meeting_label())
            self._copy_item.title = self._t("app.copyLast")
            self._quit_item.title = self._t("app.quit")
            if self._ax_item is not None:
                self._ax_item.title = self._t("app.allowAx")
            if getattr(self, "_last_status", None):
                self._status.title = self._status_text(self._last_status)

        def _key_label(self):
            return system.key_label(self.settings["dictation_key"], self.settings["ui_language"])

        def _status_text(self, msg):
            key = self._STATUS_KEYS.get(msg)
            return self._t(key, key=self._key_label()) if key else msg

        def _set_status(self, icon, msg):
            # Called from worker threads; AppKit must be touched on the main thread.
            ui.on_main(self._apply_status, icon, msg)

        def _apply_status(self, icon, msg):
            png, template, mark = self._ICONS.get(icon, ("idle.png", True, None))
            self.template = template
            self.icon = os.path.join(RES_DIR, "menubar", png)
            self._error_mark = mark
            self._refresh_title()
            self._last_status = msg
            self._status.title = self._status_text(msg)
            if icon in (ICON_RECORDING, ICON_TRANSCRIBING):
                self._ensure_pill().show_("record" if icon == ICON_RECORDING else "busy")
            elif self._pill is not None:
                self._pill.hide()

        def _ensure_pill(self):
            if self._pill is None:
                self._pill = ui.Pill.alloc().init()
                self._pill.always = self.settings["show_bar_always"]
            return self._pill

        def _refresh_title(self):
            parts = [self._error_mark] if self._error_mark else []
            text = " ".join(parts) or None
            if text != self._title_text:
                self._title_text = text
                self.title = text

        def _on_level(self, rms):
            if self._pill is not None:
                self._pill.level = rms           # plain float; read by the pill's timer

        def _on_record_state(self, recording):
            # Dictation started/stopped (worker thread): sounds, mute, pause media.
            if self.settings["sounds"]:
                ui.on_main(macos.play_sound, "Tink" if recording else "Pop")
            if recording:
                ui.on_main(self.watcher.finish)      # judge edits to the last dictation now
                self.ducker.begin(self.settings["mute_while_dictating"],
                                  self.settings["pause_media_while_dictating"])
            else:
                self.ducker.end()

        def _on_result(self, text, secs):
            self.store.add(text, secs)
            ui.on_main(self._refresh_windows)

        # ── Learning from corrections ──

        def _ask_to_learn(self, fixes):
            """You fixed words by hand: ask, one at a time, whether Kalam should learn them."""
            if not self.settings["show_learn_popup"]:
                return
            self._to_learn.extend(f for f in fixes if f not in self._to_learn)
            if self._toast is None:
                self._next_learn()

        def _next_learn(self):
            if not self._to_learn:
                return
            wrong, right = self._to_learn.pop(0)

            def yes():
                words = self.core.learner.accept(wrong, right, self.core.dictionary)
                self.store.save_dictionary(words)
                ui.on_main(self._refresh_windows)
                ui.on_main(self._next_learn)

            def no():
                self.core.learner.decline(wrong, right)
                ui.on_main(self._next_learn)
            self._show_toast(self._t("learn.title"), self._t("learn.body", wrong=wrong, right=right),
                             [(self._t("learn.yes"), yes), (self._t("learn.no"), no)], timeout=30, sound=False)

        def _copy_last(self):
            if self.store.history:
                self._copy(self.store.history[-1]["text"])

        def _copy(self, text):
            from AppKit import NSPasteboard, NSPasteboardTypeString
            pb = NSPasteboard.generalPasteboard()
            pb.clearContents()
            pb.setString_forType_(text, NSPasteboardTypeString)

        # ── Windows ──

        def _open_window(self, page=None, note_id=None):
            if self._window is None:
                self._window = ui.WebWindow.alloc().initWithApp_html_mode_(self, WEB_HTML, "main")
            if note_id:
                self._window.bridge.note_id = note_id
            if page:
                self._window.bridge.goto = page
            self._window.show()

        def _open_notepad(self, note_id=None):
            if self._notepad is None:
                self._notepad = ui.WebWindow.alloc().initWithApp_html_mode_(self, WEB_HTML, "notepad")
            if note_id:
                self._notepad.bridge.note_id = note_id
            self._notepad.show()

        def _refresh_windows(self, skip=None):
            for w in (self._window, self._notepad):
                if w is not None and w.bridge is not skip:
                    w.refresh()

        def _new_note(self):
            note = self.notes.create("")
            self._open_window(page="notes", note_id=note["id"])

        # ── Meeting notes ──

        def _meeting_label(self):
            m = getattr(self, "_meeting", None)
            return "app.meetingStart" if m is None else ("app.meetingFinishing" if m.get("stopping") else "app.meetingStop")

        def _toggle_meeting(self):
            m = self._meeting
            if m is None:
                self._start_meeting()
            elif not m.get("stopping"):
                self._stop_meeting()

        def _start_meeting(self):
            import meeting
            import cloud_engine
            key = cloud_engine.get_key()
            date = time.strftime("%d %b %H:%M")
            note = self.notes.create(self._t("meeting.title", date=date), meeting=True)
            nid = note["id"]
            self.notes.set_recording(nid, True)
            prompt = ", ".join(learn.prompt_words(self.core.dictionary))[-400:]

            def on_line(line):
                self.notes.append_transcript(nid, line["t"], line["text"], line.get("who", ""))
                ui.on_main(self._refresh_windows)

            def on_done(summary):
                sess = self._meeting["session"] if self._meeting else None
                if sess is not None:
                    self.notes.set_transcript(nid, sess.lines)
                    self.notes.set_recording(nid, False, sess.elapsed())
                if summary:
                    cur = (self.notes.get(nid) or {}).get("body", "").strip()
                    self.notes.update(nid, body=summary + ("\n\n" + cur if cur else ""))
                ui.on_main(self._meeting_finished, nid, bool(summary))

            sess = meeting.MeetingSession(
                transcribe=lambda audio, p: self._meeting_transcribe(audio, p, key),
                on_line=on_line, on_done=on_done,
                summarizer=meeting.Summarizer(key) if key else None,
                fix=self.core.learner.apply, prompt=prompt, open_mic=_best_input_device)
            cap = macos.SystemAudioCapture(lambda s: sess.push("Them", s), self._meeting_capture_error)
            self._meeting = {"session": sess, "capture": cap, "note": nid, "stopping": False}
            sess.start()
            try:
                cap.start()
            except Exception as e:
                self._meeting_capture_error(str(e))
            self._meet_item.title = self._t(self._meeting_label())
            self._open_window(page="notes", note_id=nid)

        def _meeting_capture_error(self, msg):
            print(f"meeting call sound: {msg}", flush=True)
            ui.on_main(lambda: self._show_toast(self._t("meeting.callSound"), msg, [], timeout=15, sound=False))

        def _meeting_transcribe(self, audio, prompt, key):
            """One 15–30 s piece: Groq's full large-v3 (best for Arabic), else the offline backup."""
            import cloud_engine
            import meeting
            from mlx_engine import speech_only
            audio = speech_only(audio, 500)
            if len(audio) < SAMPLE_RATE // 3:
                return ""
            if key:
                for attempt in range(3):
                    try:
                        segs = cloud_engine.groq_transcribe(audio, key, None, prompt or None, timeout=30,
                                                            model=meeting.TRANSCRIBE_MODEL, segments=True)
                        return meeting.clean_segments(segs)
                    except Exception as e:
                        code = getattr(e, "code", None)
                        print(f"meeting piece on Groq failed ({e})", flush=True)
                        if code == 429:
                            time.sleep(min(float(e.headers.get("retry-after") or 10), 30))
                            continue
                        break
            with self.core.model_lock:
                model = self.core.model
                if model is None:
                    return ""
                if hasattr(model, "_backup_transcribe"):
                    segments, _ = model._backup_transcribe(audio, None, prompt)
                else:
                    segments, _ = model.transcribe(audio, language=self.core._language_for(audio),
                                                   initial_prompt=prompt, vad_filter=False)
                text = " ".join(x.text for x in segments).strip()
                try:
                    import mlx.core as mx
                    mx.clear_cache()
                except Exception:
                    pass
                return text

        def _stop_meeting(self):
            m = self._meeting
            m["stopping"] = True
            m["capture"].stop()
            self._meet_item.title = self._t(self._meeting_label())
            threading.Thread(target=m["session"].stop, daemon=True, name="meeting-stop").start()

        def _meeting_finished(self, nid, has_summary):
            self._meeting = None
            self._meet_item.title = self._t(self._meeting_label())
            self._refresh_windows()
            self._show_toast(self._t("meeting.done"),
                             self._t("meeting.doneBody" if has_summary else "meeting.noSummary"),
                             [(self._t("meeting.open"), lambda: ui.on_main(lambda: self._open_window(page="notes", note_id=nid)))],
                             timeout=30)

        # ── Toasts ──

        def _show_toast(self, title, body, buttons, timeout=20, sound=True):
            if self._toast is not None:
                self._toast.close()
            t = ui.Toast.alloc().initWithTitle_body_buttons_(title, body, buttons)

            def closed(tt):
                if self._toast is tt:
                    self._toast = None
            t.on_close = closed
            self._toast = t
            t.show_(timeout)
            if sound and self.settings["sounds"]:
                macos.play_sound("Glass")

        # ── Once a second: download progress ──

        def _tick(self, _=None):
            self._ticks += 1
            now = time.time()
            if self._ticks % KEEP_WARM_EVERY == 0:
                threading.Thread(target=self.core.keep_warm, daemon=True).start()
            if self.models.downloading and self._ticks % 2 == 0:
                self._refresh_windows()                    # download progress in Settings
            if self.phrase_rec.active and now - self.phrase_rec.started > 30:
                self._voice_test_stop()                    # forgot to press Stop
                self._refresh_windows()

        # ── Settings ──

        def _apply_settings(self, keys, startup=False):
            s = self.settings
            for k in keys:
                v = s[k]
                if k == "launch_at_login" and (v or not startup):
                    macos.set_launch_at_login(v, FROZEN, sys.executable, os.path.abspath(__file__))
                elif k == "show_in_dock" and (v or not startup):
                    macos.set_dock_icon(v)
                elif k == "show_bar_always" and (v or not startup):
                    self._ensure_pill().set_always(v)
                elif k == "keep_on_clipboard":
                    global KEEP_ON_CLIPBOARD
                    KEEP_ON_CLIPBOARD = bool(v)
                elif k in ("ui_language", "dictation_key"):
                    self._apply_language()
                elif k == "speech_model" and not startup:
                    self._load_chosen_model()
                elif k == "dictation_language" and not startup:
                    threading.Thread(target=self.core.set_arabic, args=(v != "en",), daemon=True).start()

        # ── Speech model ──

        def _load_chosen_model(self):
            """Use the model picked in Settings. One that isn't downloaded yet is fetched in the
            background while the current (or built-in) model keeps working."""
            choice = self.settings["speech_model"]
            if choice == "cloud" and not self.models._part_ready("lite"):
                self.models.download("lite", lambda ok: ui.on_main(self._refresh_windows))   # offline backup
            if self.models.ready(choice):
                self._start_model_load(choice)
                return
            if self.core.model is None and not self._model_loading:
                self._start_model_load("tiny")
            self.models.download(choice, lambda ok: self._model_downloaded(choice, ok))

        def _start_model_load(self, choice):
            self._model_loading = choice
            threading.Thread(target=self._load_model_worker, args=(choice,), daemon=True,
                             name="load_model").start()

        def _load_model_worker(self, choice):
            try:
                ok = self.core.load_model(self.models.path(choice), self.models.label(choice),
                                          self.models.engine(choice), self.models.dialect_prompt(choice))
                if not ok and choice != "tiny":
                    ui.on_main(self._show_toast, self._t("toast.mlxFailed"), self._t("toast.mlxFailedBody"),
                               [(self._t("toast.ok"), None)], 15)
                    if self.core.model is None:
                        self.core.load_model(self.models.path("tiny"), self.models.label("tiny"))
            finally:
                self._model_loading = None
                ui.on_main(self._refresh_windows)

        def _model_downloaded(self, choice, ok):
            if ok and self.settings["speech_model"] == choice:
                self._model_loading = choice
                self._load_model_worker(choice)          # already on the download thread
            elif not ok:
                ui.on_main(self._show_toast, self._t("toast.dlFailed"),
                           self._t("toast.dlFailedBody", error=self.models.error), [(self._t("toast.ok"), None)], 20)
            ui.on_main(self._refresh_windows)

        def _model_state(self):
            choice = self.settings["speech_model"]
            return {"choice": choice, "active": self.core.model_label,
                    "loading": bool(self._model_loading),
                    "downloading": self.models.downloading, "progress": self.models.progress(),
                    "ready": self.models.ready(choice), "error": self.models.error}

        # ── Messages from the web pages ──

        def state_for(self, bridge):
            st = self.store.state()
            st["settings"] = self.settings.all()
            st["options"] = setting_options()
            lang, current = self.settings["ui_language"], self.settings["dictation_key"]
            keys = system.DICTATION_KEY_PRESETS + ([] if current in system.DICTATION_KEY_PRESETS else [current])
            st["options"]["dictation_key"] = [(k, system.key_label(k, lang)) for k in keys]
            st["key_label"] = self._key_label()
            st["fixes"] = dict(self.core.learner.fixes)
            if self._cloud_key_set is None:
                import cloud_engine
                self._cloud_key_set = bool(cloud_engine.get_key())
            st["cloud_key"] = self._cloud_key_set
            st["cloud_error"] = getattr(self.core.model, "last_error", None)
            st["notes"] = self.notes.summaries()
            st["note"] = self.notes.get(bridge.note_id) if bridge.note_id else None
            st["model"] = self._model_state()
            st["glass"] = True                    # the window has native frosted glass behind the page
            st["voicetest"] = dict(self.voicetest.state(), recording=self.phrase_rec.phrase_id,
                                   rec_started=self.phrase_rec.started, running=self._vt_progress,
                                   model=self.core.model_label,
                                   language=self.settings["dictation_language"])
            st["goto"], bridge.goto = getattr(bridge, "goto", None), None
            return st

        def handle_message(self, msg, bridge):
            """Runs a button's action. Failures are shown and logged instead of failing silently."""
            try:
                return self._handle_message(msg, bridge)
            except Exception as e:
                import traceback
                traceback.print_exc()
                self._show_toast(self._t("toast.failed"), f"{msg.get('type')}: {e}", [("OK", None)], timeout=15)
                return False

        def _handle_message(self, msg, bridge):
            """Returns False when the sender doesn't need a re-render."""
            kind = msg.get("type")
            if kind == "saveDictionary":
                self.store.save_dictionary([str(w) for w in msg.get("words", [])])
            elif kind == "saveCloudKey":
                import cloud_engine
                cloud_engine.set_key(str(msg.get("key", "")))
                self._cloud_key_set = bool(cloud_engine.get_key())
                if hasattr(self.core.model, "reload_key"):
                    self.core.model.reload_key()
            elif kind == "saveFixes":
                self.core.learner.save_fixes(dict(msg.get("fixes", {})))
            elif kind == "saveSnippets":
                self.store.save_snippets({str(k): str(v) for k, v in dict(msg.get("snippets", {})).items()})
            elif kind == "clearHistory":
                num = lambda v: float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None
                start, end = num(msg.get("from")), num(msg.get("to"))
                if ("from" in msg or "to" in msg) and start is None and end is None:
                    return False                      # a range that didn't make sense: clear nothing
                self.store.clear_history(start, end)
            elif kind == "saveSettings":
                changed = self.settings.update(dict(msg.get("changes", {})))
                self._apply_settings(changed)
                self._refresh_windows()
                return False
            elif kind == "retryModel":
                self.models.error = None
                self._load_chosen_model()
            elif kind == "captureKey":
                self.hotkey.paused = bool(msg.get("on"))   # the key being chosen mustn't start dictation
                return False
            elif kind == "setDictationKey":
                self.hotkey.paused = False
                code = system.keycode_from_js(msg.get("code", ""))
                if code is not None and self.settings.update({"dictation_key": code}):
                    self._apply_settings(["dictation_key"])
                self._refresh_windows()
                return False
            elif kind == "openNote":
                bridge.note_id = msg.get("id")
            elif kind == "newNote":
                bridge.note_id = self.notes.create(str(msg.get("title", "")))["id"]
                self._refresh_windows(skip=bridge)
            elif kind == "updateNote":
                self.notes.update(str(msg.get("id")), title=msg.get("title"), body=msg.get("body"))
                self._refresh_windows(skip=bridge)    # don't re-render the window being typed in
                return False
            elif kind == "deleteNote":
                nid = str(msg.get("id"))
                self.notes.delete(nid)
                for b in (bridge, self._window and self._window.bridge, self._notepad and self._notepad.bridge):
                    if b is not None and b.note_id == nid:
                        b.note_id = None
                self._refresh_windows()
                return False
            elif kind == "copyNote":
                self._copy(self.notes.to_markdown(str(msg.get("id"))))
                return False
            elif kind == "exportNote":
                self._export_note(str(msg.get("id")))
                return False
            elif kind == "openNotepad":
                self._open_notepad(msg.get("id") or bridge.note_id)
                return False
            elif kind == "openMain":
                self._open_window(page="notes", note_id=msg.get("id"))
                return False
            elif kind == "voiceTestRecord":
                pid = str(msg.get("id"))
                if self.phrase_rec.phrase_id == pid:
                    self._voice_test_stop()
                else:
                    if self.phrase_rec.active:
                        self._voice_test_stop()
                    if self.voicetest.phrase(pid):
                        self.phrase_rec.start(pid)
                self._refresh_windows()
                return False
            elif kind == "voiceTestPlay":
                path = self.voicetest.audio_path(str(msg.get("id")))
                if path:
                    macos.play_file(path)
                return False
            elif kind == "voiceTestAdd":
                self.voicetest.add(str(msg.get("text", "")))
            elif kind == "voiceTestRemove":
                self.voicetest.remove(str(msg.get("id")))
            elif kind == "voiceTestRun":
                self._voice_test_run()
                return False
            elif kind == "voiceTestExport":
                self._voice_test_export()
                return False
            elif kind == "openPrivacy":
                pane = {"mic": "Privacy_Microphone"}.get(msg.get("pane"), "Privacy")
                os.system(f'open "x-apple.systempreferences:com.apple.preference.security?{pane}"')
                return False
            return True

        # ── Voice test ──

        def _voice_test_stop(self):
            pid, samples = self.phrase_rec.stop()
            if pid and samples is not None and len(samples) > SAMPLE_RATE * 0.3:
                self.voicetest.save_recording(pid, samples)
            elif pid:
                self._show_toast("Nothing recorded", "Check the microphone and try that phrase again.",
                                 [("OK", None)], timeout=8)

        def _voice_test_run(self):
            if self._vt_progress is not None:
                return
            if self.core.model is None:
                self._show_toast("Not ready yet", "The speech model is still loading.", [("OK", None)], timeout=8)
                return
            phrases = self.voicetest.recorded()
            if not phrases:
                self._show_toast("Record some phrases first", "Click Record next to a phrase, read it, then click Stop.",
                                 [("OK", None)], timeout=8)
                return
            self._vt_progress = {"done": 0, "total": len(phrases)}
            self._refresh_windows()
            threading.Thread(target=self._voice_test_worker, args=(phrases,), daemon=True).start()

        def _voice_test_worker(self, phrases):
            per = {}
            try:
                for p in phrases:
                    audio = voicetest.read_wav(self.voicetest.audio_path(p["id"]))
                    t = time.perf_counter()
                    heard = self.core.transcribe_raw(audio)
                    errors, words = voicetest.word_errors(p["text"], heard)
                    per[p["id"]] = {"heard": heard, "errors": errors, "words": words,
                                    "secs": round(time.perf_counter() - t, 2)}
                    self._vt_progress = {"done": len(per), "total": len(phrases)}
                    ui.on_main(self._refresh_windows)
                self.voicetest.set_results(self.core.model_label, self.settings["dictation_language"], per)
            except Exception as e:
                import traceback
                traceback.print_exc()
                ui.on_main(self._show_toast, "Voice test failed", str(e), [("OK", None)], 15)
            finally:
                self._vt_progress = None
                ui.on_main(self._voice_test_done)

        def _voice_test_done(self):
            self._refresh_windows()
            r = self.voicetest.state()["results"]
            if r:
                self._show_toast("Voice test finished",
                                 f"{r['accuracy']:.0%} of words right across {len(r['per'])} phrases.",
                                 [("OK", None)], timeout=10, sound=False)

        def _voice_test_export(self):
            if not self.voicetest.recorded():
                self._show_toast("Nothing to export", "Record some phrases first.", [("OK", None)], timeout=8)
                return
            from AppKit import NSSavePanel, NSApp as _NSApp
            panel = NSSavePanel.savePanel()
            panel.setNameFieldStringValue_("voice-test.zip")
            _NSApp.activateIgnoringOtherApps_(True)
            if panel.runModal() == 1:
                path = str(panel.URL().path())
                n = self.voicetest.export_zip(path)
                self._show_toast("Voice test exported", f"{n} recordings saved to {path}", [("OK", None)],
                                 timeout=8, sound=False)

        def _export_note(self, note_id):
            note = self.notes.get(note_id)
            if note is None:
                return
            from AppKit import NSSavePanel, NSApp as _NSApp
            panel = NSSavePanel.savePanel()
            name = re.sub(r'[/:\\]', "-", note["title"] or "Untitled note")
            panel.setNameFieldStringValue_(f"{name}.md")
            _NSApp.activateIgnoringOtherApps_(True)
            if panel.runModal() == 1:
                path = str(panel.URL().path())
                with open(path, "w") as f:
                    f.write(self.notes.to_markdown(note_id))
                self._show_toast(self._t("toast.exported"), path, [(self._t("toast.ok"), None)], timeout=6, sound=False)

        def _quit(self):
            rumps.quit_application()


# ─── Entry ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Packaged app: stop multiprocessing helper processes from relaunching the whole app.
    import multiprocessing
    multiprocessing.freeze_support()
    if len(sys.argv) == 3 and sys.argv[1] == "--selftest":
        # Diagnostic: transcribe a 16 kHz mono WAV and print the result or traceback.
        import traceback, wave
        w = wave.open(sys.argv[2])
        audio = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        need = ["web/index.html", "web/img/header-voice.webp", "web/img/header-screen.webp",
                "web/img/header-megaphone.webp", "web/img/header-writer.webp", "web/img/header-voice-ar.webp",
                "web/img/header-screen-ar.webp", "web/img/header-megaphone-ar.webp", "web/img/header-writer-ar.webp",
                "web/img/app-icon.webp",
                "web/fonts/readex-pro-arabic-wght-normal.woff2", "menubar/idle.png", "menubar/recording.png"]
        missing = [n for n in need if not os.path.exists(os.path.join(RES_DIR, n))]
        print("WEB ASSETS OK" if not missing else f"WEB ASSETS MISSING: {missing}", flush=True)
        try:     # the accurate model is downloaded by the app itself: check HTTPS works in the bundle
            import tempfile
            from huggingface_hub import hf_hub_download
            hf_hub_download("mobiuslabsgmbh/faster-whisper-large-v3-turbo", "config.json",
                            cache_dir=tempfile.mkdtemp())
            print("DOWNLOAD OK", flush=True)
        except Exception:
            traceback.print_exc()
        try:     # the accurate model runs on the graphics chip: check MLX and its tokenizer are bundled
            import mlx_engine
            mlx_engine._skip_word_timings()
            from mlx_whisper.tokenizer import get_tokenizer
            get_tokenizer(True, num_languages=100, language="ar")
            import mlx_whisper  # noqa: F401
            print("MLX BUNDLE OK", flush=True)
            print("MLX GPU:", "OK" if mlx_engine.available() else "not available on this machine", flush=True)
        except Exception:
            traceback.print_exc()
        core = DictationCore(on_status_change=lambda i, m: print(i, m, flush=True))
        core.load_model()
        try:
            t = time.perf_counter()
            segs, _ = core.model.transcribe(audio, language=LANGUAGE, vad_filter=True,
                                            vad_parameters=dict(min_silence_duration_ms=300), **DECODE)
            text = _clean_text(" ".join(s.text for s in segs))
            print(f"TIME: {time.perf_counter() - t:.2f}s", flush=True)
            print("OUT:", text)
        except Exception:
            traceback.print_exc()
        sys.exit(0)
    if HAS_RUMPS:
        MenuBarApp().run()
    else:
        core   = DictationCore(on_status_change=lambda i, m: print(f"\r{i} {m:<60}", end="", flush=True))
        hotkey = HotkeyListener(core)
        threading.Thread(target=core.load_model, daemon=True).start()
        hotkey.start()
        try:
            while True: time.sleep(1)
        except KeyboardInterrupt:
            print("\nBye!")
