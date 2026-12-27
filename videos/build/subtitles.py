"""Write YouTube subtitles (SRT) for a rendered lesson. The text is the script, not a transcription.

  python videos/build/subtitles.py videos/07_security ~/Movies/ai-engineering-videos/07-security/security.srt

Run it after render.py: beat times come from timing.json, word times from cues.py. At most two lines of 42 characters.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

import tts
from cues import times
from render import FPS, load

LINE, LONGEST, GAP = 42, 7.0, 0.04            # characters per line; seconds a subtitle may stay; seconds between two
WEAK = set("a an the of to in on for with at by from and or but that is are was its it's your this these as if not".split())


def split_lines(text: str) -> list[str] | None:
    if len(text) <= LINE:
        return [text]
    cuts = [m.start() for m in re.finditer(" ", text) if m.start() <= LINE and len(text) - m.start() - 1 <= LINE]
    if not cuts:
        return None
    word = lambda c: text[:c].split()[-1].lower()
    c = min(cuts, key=lambda c: abs(c - len(text) / 2) + 8 * (word(c) in WEAK) - 8 * (text[c - 1] in ",.;:?!"))
    return [text[:c], text[c + 1:]]


def pieces(text: str) -> list[tuple[int, str]]:
    """Cut one beat into subtitles (position, text): fewest pieces, cut after a sentence, then after a comma."""
    words = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    best = [(0.0, None)] + [(1e9, None)] * len(words)
    for j in range(1, len(words) + 1):
        end, last = words[j - 1][1], text[words[j - 1][0]:words[j - 1][1]]
        cost = 0 if j == len(words) or last[-1] in ".?!" else 3 if last[-1] in ",;:" else 14 if last.lower() in WEAK else 8
        for i in range(j - 1, -1, -1):
            part = text[words[i][0]:end]
            if len(part) > 2 * LINE + 1:
                break
            if not split_lines(part):
                continue
            inside = len(re.findall(r"[.?!] ", part))              # a sentence ends in the middle of the subtitle
            total = best[i][0] + cost + 4 + 3 * inside + 6 * (len(part) < 24)
            if total < best[j][0]:
                best[j] = (total, i)
    out, j = [], len(words)
    while j:
        i = best[j][1]
        out.append((words[i][0], text[words[i][0]:words[j - 1][1]]))
        j = i
    return out[::-1]


def stamp(t: float) -> str:
    ms = round(t * 1000)
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def speech_starts(wav: Path) -> np.ndarray:
    """Seconds at which speech starts again after a pause of at least 0.18 s."""
    a, step = sf.read(wav)[0], tts.RATE // 100
    loud = np.flatnonzero(np.abs(a[:len(a) // step * step]).reshape(-1, step).max(1) > 0.012)
    return loud[1:][np.diff(loud) > 18] / 100


def snap(t: float, starts: np.ndarray, limit: float) -> float:
    """The transcription can be off by up to a second; a new sentence starts after a pause that is easy to find."""
    near = starts[np.argmin(np.abs(starts - t))] if len(starts) else t
    return float(near) if abs(near - t) < limit else t


def subtitles(lesson_dir: Path) -> list[tuple[float, float, str]]:
    lesson, work = load(lesson_dir / "lesson.py"), tts.CACHE / "work" / lesson_dir.name
    clips, start, out = json.loads((work / "words.json").read_text()), 0.0, []
    for ch in lesson.CHAPTERS:
        for t in json.loads((work / ch["id"] / "timing.json").read_text()):
            text = t["text"].replace("|", "")
            parts = pieces(text)
            wav = tts.synth(text, lesson.VOICE)
            starts = speech_starts(wav)
            limit = lambda p: {".": 1.4, "?": 1.4, "!": 1.4, ":": 0.8, ";": 0.5, ",": 0.5}.get(text[:p].rstrip()[-1], 0)
            begin = [start + (snap(s, starts, limit(p)) if p else s)
                     for (p, _), s in zip(parts, times(text, clips[wav.stem], [p for p, _ in parts]))]
            ends = begin[1:] + [start + min(t["speech"] + 0.4, t["frames"] / FPS)]
            out += [(b, min(e - GAP, b + LONGEST), "\n".join(split_lines(p))) for b, e, (_, p) in zip(begin, ends, parts)]
            start += t["frames"] / FPS
    return out


if __name__ == "__main__":
    out = Path(sys.argv[2]).expanduser()
    subs = subtitles(Path(sys.argv[1]).resolve())
    out.write_text("".join(f"{i}\n{stamp(a)} --> {stamp(b)}\n{t}\n\n" for i, (a, b, t) in enumerate(subs, 1)), encoding="utf-8")
    print(len(subs), "subtitles,", stamp(subs[-1][1]), out)
