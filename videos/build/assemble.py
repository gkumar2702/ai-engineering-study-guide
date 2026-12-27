"""Join the rendered chapters into one MP4 and print the YouTube chapter times.

  python videos/build/assemble.py videos/01_llm_basics ~/Movies/ai-engineering-videos/01-llm-basics/llm-basics.mp4
"""
import json
import sys
from pathlib import Path

import tts
from render import FPS, ff, load

lesson_dir, out = Path(sys.argv[1]), Path(sys.argv[2]).expanduser()
lesson = load(lesson_dir / "lesson.py")
work = tts.CACHE / "work" / lesson_dir.resolve().name
start, chapters = 0, []
for ch in lesson.CHAPTERS:
    timing = json.loads((work / ch["id"] / "timing.json").read_text())
    assert [t["text"] for t in timing] == ch["beats"], f"{ch['id']} is out of date: run render.py"
    chapters.append(f"{int(start // 60)}:{int(start % 60):02d} {ch['title']}")
    start += sum(t["frames"] for t in timing) / FPS
(work / "video.txt").write_text("".join(f"file '{ch['id']}/{i:02d}.mp4'\n" for ch in lesson.CHAPTERS for i in range(len(ch["beats"]))))
(work / "audio.txt").write_text("".join(f"file '{ch['id']}/audio.wav'\n" for ch in lesson.CHAPTERS))
out.parent.mkdir(parents=True, exist_ok=True)
# video is copied from the silent beat clips, so it can't drift; audio is encoded once from the WAV files, so there are no gaps between chapters
ff("-f", "concat", "-safe", 0, "-i", work / "video.txt", "-f", "concat", "-safe", 0, "-i", work / "audio.txt",
   "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-ar", 48000,
   "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", out)
(work / "chapters.txt").write_text("\n".join(chapters) + "\n")
print("\n".join(chapters), f"\ntotal {start / 60:.1f} min", out)
