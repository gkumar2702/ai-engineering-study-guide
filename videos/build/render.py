"""Build a lesson: narration, frames, one clip per beat, then one MP4 per chapter.

  python videos/build/render.py videos/01_llm_basics [chapter_id ...]
"""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import soundfile as sf
from playwright.sync_api import sync_playwright

import tts

FPS, GAP = 30, 0.6                       # GAP: seconds of silence after each beat
PER_FRAME = tts.RATE // FPS
FF = imageio_ffmpeg.get_ffmpeg_exe()
BUILD = Path(__file__).parent


def load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ff(*args):
    subprocess.run([FF, "-y", "-loglevel", "error", *map(str, args)], check=True)


def capture(scene: Path, n_beats: int, out: Path):
    """Save the transition frames of each beat; the last frame is the still image that is held."""
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1920, "height": 1080})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(scene.resolve().as_uri())
        page.evaluate("document.fonts.ready")
        for i in range(n_beats):
            d = out / f"{i:02d}"
            d.mkdir(parents=True, exist_ok=True)
            for old in d.glob("*.png"):
                old.unlink()
            page.evaluate(f"setStep({i})")
            end = page.evaluate("seek(0)")
            moving = page.evaluate("document.getAnimations().map(a => { const t = a.effect.getComputedTiming(); return [t.delay, t.endTime]; })")
            k = 0
            while k * 1000 / FPS < end:
                t, png = k * 1000 / FPS, d / f"{k:03d}.png"
                if k and not any(a < t and t - 1000 / FPS < b for a, b in moving):
                    os.link(d / f"{k - 1:03d}.png", png)          # nothing moved since the last frame
                else:
                    page.evaluate(f"seek({t})")
                    page.screenshot(path=png)
                k += 1
            page.evaluate("settle()")
            errors += [f"beat {i}: {e}" for e in page.evaluate("overflow()")]
            page.screenshot(path=d / f"{k:03d}.png")
        browser.close()
        if errors:
            raise RuntimeError(errors)


def build_chapter(lesson_dir: Path, lesson, ch: dict, work: Path) -> Path:
    scene = lesson_dir / "scenes" / f"{ch['id']}.html"
    out = work / ch["id"]
    out.mkdir(parents=True, exist_ok=True)
    sources = [scene, scene.parent / "figures.js", BUILD / "theme.css", BUILD / "player.js", BUILD / "kit.js"]
    sources += [p for p in [scene.parent / "cues.js"] if p.exists()]
    key = hashlib.sha256(b"".join(s.read_bytes() for s in sources) + str(len(ch["beats"])).encode()).hexdigest()
    stamp = out / "frames.key"
    fresh = stamp.exists() and stamp.read_text() == key
    with ThreadPoolExecutor(1) as pool:   # capture frames while the narration is generated
        job = None if fresh else pool.submit(capture, scene, len(ch["beats"]), out)
        wavs = [tts.synth(b, lesson.VOICE) for b in ch["beats"]]
        if job:
            job.result()
            stamp.write_text(key)

    audio, timing, start = [], [], 0
    for i, (text, wav) in enumerate(zip(ch["beats"], wavs)):
        a, _ = sf.read(wav, dtype="float32")
        n = max(int(np.ceil((len(a) / tts.RATE + GAP + ch.get("hold", {}).get(i, 0)) * FPS)), len(list((out / f"{i:02d}").glob("*.png"))))
        audio.append(np.pad(a, (0, n * PER_FRAME - len(a))))      # audio and video lengths match exactly
        timing.append({"start": start / FPS, "speech": len(a) / tts.RATE, "frames": n, "text": text})
        start += n
    sf.write(out / "audio.wav", np.concatenate(audio), tts.RATE)
    (out / "timing.json").write_text(json.dumps(timing, indent=1))

    def encode(i):
        ff("-framerate", FPS, "-i", out / f"{i:02d}" / "%03d.png",
           "-vf", f"tpad=stop_mode=clone:stop={timing[i]['frames']},format=yuv420p", "-frames:v", timing[i]["frames"],
           "-c:v", "libx264", "-preset", "veryfast", "-crf", 18, "-threads", 2, out / f"{i:02d}.mp4")
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(encode, range(len(timing))))
    (out / "list.txt").write_text("".join(f"file '{i:02d}.mp4'\n" for i in range(len(timing))))
    mp4 = work / f"{ch['id']}.mp4"
    ff("-f", "concat", "-safe", 0, "-i", out / "list.txt", "-i", out / "audio.wav", "-c:v", "copy",
       "-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", 48000, "-c:a", "aac", "-b:a", "160k", mp4)
    return mp4


if __name__ == "__main__":
    lesson_dir = Path(sys.argv[1])
    lesson = load(lesson_dir / "lesson.py")
    figures = load(lesson_dir / "figures.py").FIGURES
    text = "const FIGURES = " + json.dumps(figures) + ";\n"
    target = lesson_dir / "scenes/figures.js"
    if not target.exists() or target.read_text() != text:
        target.write_text(text)
    work = tts.CACHE / "work" / lesson_dir.resolve().name
    for ch in lesson.CHAPTERS:
        if len(sys.argv) == 2 or ch["id"] in sys.argv[2:]:
            print(build_chapter(lesson_dir, lesson, ch, work))
