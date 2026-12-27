"""Find when each "|" in the narration is spoken, so scenes can show an item at that moment.

  python videos/build/cues.py videos/02_rag      writes scenes/cues.js and work/words.json

In a scene, at(step, n) is the delay of the n-th "|" in that step's narration.
"""
import difflib
import json
import re
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
import numpy as np

import tts

norm = lambda s: re.sub(r"[^a-z0-9 ]", " ", re.sub(r"['’]", "", s.lower())).split()


def times(beat: str, clip: dict, positions: list[int]) -> list[float]:
    """Seconds at which the text at these character positions of a beat is spoken. clip: transcription from words.json."""
    heard = [(t, n) for t, w in clip["w"] for n in norm(w)]
    script = norm(tts.spoken(beat))
    pairs = [(0, 0.0)]                                               # script word -> second
    for a, b, n in difflib.SequenceMatcher(None, script, [w for _, w in heard], False).get_matching_blocks():
        pairs += [(a + k, heard[b + k][0]) for k in range(n)]
    pairs.append((len(script), clip["dur"]))
    return [float(np.interp(len(norm(tts.spoken(beat[:p]))), *zip(*pairs))) for p in positions]


def main(lesson_dir: Path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("lesson", lesson_dir / "lesson.py")
    lesson = importlib.util.module_from_spec(spec); spec.loader.exec_module(lesson)
    store = tts.CACHE / "work" / lesson_dir.name / "words.json"
    store.parent.mkdir(parents=True, exist_ok=True)
    words = json.loads(store.read_text()) if store.exists() else {}
    model, cues = None, {}
    for ch in lesson.CHAPTERS:
        cues[ch["id"]] = []
        for i, beat in enumerate(ch["beats"]):
            wav = tts.synth(beat, lesson.VOICE)
            if wav.stem not in words:
                if model is None:
                    from faster_whisper import WhisperModel
                    model = WhisperModel("base.en", device="cpu", compute_type="int8", cpu_threads=6)
                raw = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-i", str(wav), "-ar", "16000", "-ac", "1", "-f", "f32le", "-"], capture_output=True).stdout
                segments, _ = model.transcribe(np.frombuffer(raw, np.float32), word_timestamps=True, beam_size=1)
                words[wav.stem] = {"dur": len(raw) / 64000, "w": [[round(w.start, 2), w.word.strip()] for s in segments for w in s.words]}
                store.write_text(json.dumps(words))
            heard = [(t, n) for t, w in words[wav.stem]["w"] for n in norm(w)]
            script = norm(tts.spoken(beat))
            cues[ch["id"]].append([round(1000 * t) for t in times(beat, words[wav.stem], [m.start() for m in re.finditer(r"\|", beat)])])
            diff = [(" ".join(script[a:b]), " ".join(w for _, w in heard[c:d])) for op, a, b, c, d in
                    difflib.SequenceMatcher(None, script, [w for _, w in heard], False).get_opcodes() if op != "equal"]
            if diff:
                print(f"{ch['id']}/{i:02d}", diff)
    (lesson_dir / "scenes/cues.js").write_text("const CUES = " + json.dumps(cues) + ";\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
