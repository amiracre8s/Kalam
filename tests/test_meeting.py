import os
import sys
import threading

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import meeting


def _tone(secs, amp=0.1):
    t = np.arange(int(secs * 16000)) / 16000
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def test_chunker_cuts_at_pause_after_min():
    ch = meeting.Chunker(min_secs=2, max_secs=5, pause_secs=0.5)
    audio = np.concatenate([_tone(2.5), np.zeros(8000, np.float32), _tone(1.0)])
    pieces = ch.feed(audio)
    assert len(pieces) == 1 and pieces[0][0] == 0
    assert 2.5 <= len(pieces[0][1]) / 16000 <= 3.1
    start, rest = ch.flush()
    assert abs(start - len(pieces[0][1]) / 16000) < 1e-6 and len(rest) > 0


def test_chunker_forces_cut_at_max():
    ch = meeting.Chunker(min_secs=2, max_secs=4)
    pieces = ch.feed(_tone(9))
    assert pieces and all(len(a) <= 4 * 16000 for _, a in pieces)


def test_converter_48k_stereo_to_16k_mono():
    c = meeting.SystemAudioConverter()
    frames = 4800
    stereo = np.ones(frames * 2, np.float32)
    assert len(c.convert(stereo, frames)) == 1600


def test_clean_segments_drops_invented_and_repeats():
    segs = [{"text": " Hello team."}, {"text": "Hello team."}, {"text": "شكرا."},
            {"text": "noise", "no_speech_prob": 0.9, "avg_logprob": -0.9}, {"text": " نبدأ الاجتماع."}]
    assert meeting.clean_segments(segs) == "Hello team. نبدأ الاجتماع."


def test_drop_echo():
    lines = [{"t": 0, "who": "Them", "text": "Can you send the budget by Thursday"},
             {"t": 3, "who": "Me", "text": "can you send the budget by Thursday"},
             {"t": 8, "who": "Me", "text": "Yes I will send it tomorrow morning"}]
    kept = meeting.drop_echo(lines)
    assert [l["t"] for l in kept] == [0, 8]


def test_summarizer_parts_and_final():
    calls = []

    def fake_chat(key, prompt, **kw):
        calls.append(prompt)
        return "FINAL" if "Combine" in prompt else f"part{len(calls)}"
    s = meeting.Summarizer("k", chat_fn=fake_chat)
    lines = [{"t": i * 20, "who": "Me", "text": "word " * 60} for i in range(80)]
    s.maybe_summarize(lines[:10])
    assert not calls                       # not enough yet
    s.maybe_summarize(lines)
    assert len(s.parts) >= 2
    assert s.final(lines) == "FINAL"
    assert s.done_upto == len(lines)


def test_session_runs_pieces_and_finishes():
    done = threading.Event()
    got = {}
    sess = meeting.MeetingSession(transcribe=lambda a, p: "hello", on_line=lambda l: None,
                                  on_done=lambda s: (got.update(s=s), done.set()),
                                  summarizer=meeting.Summarizer("k", chat_fn=lambda k, p, **kw: "SUM"))
    sess.running = True
    sess.started = 0
    threading.Thread(target=sess._work_loop, daemon=True).start()
    sess.push("Them", _tone(20))
    sess.stop()
    assert done.wait(5)
    assert got["s"] == "SUM" and sess.lines and sess.lines[0]["who"] == "Them"
