# Video lesson builder

Turns a narration script and HTML scenes into an MP4. Everything runs on this computer.

| File | What it does |
| --- | --- |
| `tts.py` | Narration with Kokoro (Apache 2.0), one WAV per beat, cached. `SAY` lists how terms are pronounced |
| `kit.js`, `player.js`, `theme.css` | Drawing helpers, step player with a check for text that doesn't fit, styles |
| `cues.py` | Finds when each `\|` in the narration is spoken, and lists words the transcription heard differently |
| `render.py` | Captures the scenes, matches them to the narration, writes one MP4 per chapter |
| `assemble.py` | Joins the chapters at -14 LUFS (YouTube's level) and prints the YouTube chapter times |
| `subtitles.py` | Writes the SRT subtitles from the script and the word times. Run it after the render |

A lesson folder has `lesson.py` (narration: one string per beat, and beat N is shown with step N of the scene), `scenes/<chapter id>.html`, `figures.py` (numbers computed with the guide's code) and, for topic 1, `model_figures.py` (output of a real model, saved to JSON).

A `|` in the narration marks when an item should appear. `cues.py` writes the times to `scenes/cues.js`, and a scene uses them with `at(step, n)`. `data-delay` (milliseconds) shows an element when it is spoken, not at the start of the step. `hold` in `lesson.py` adds silence after a question. Check the licence of any model whose output is shown: SmolLM2 (Apache 2.0) is fine, OPT is not.

## Setup

```bash
python3 -m venv ~/.cache/ai-engineering-videos/venv
~/.cache/ai-engineering-videos/venv/bin/pip install -r videos/build/requirements.txt
~/.cache/ai-engineering-videos/venv/bin/playwright install chromium
mkdir -p ~/.cache/ai-engineering-videos/model && cd ~/.cache/ai-engineering-videos/model
curl -LO https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx
curl -LO https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin
```

## Build

```bash
PY=~/.cache/ai-engineering-videos/venv/bin/python
$PY videos/build/cues.py videos/02_rag                          # reveal times, for lessons that use |
$PY videos/build/render.py videos/01_llm_basics                 # all chapters
$PY videos/build/render.py videos/01_llm_basics 05_sampling     # one chapter
$PY videos/build/assemble.py videos/01_llm_basics ~/Movies/ai-engineering-videos/01-llm-basics/llm-basics.mp4
```

The fonts in `fonts/` (Inter, JetBrains Mono) are under the SIL Open Font License. The macOS voices are not used: the macOS licence doesn't allow publishing them.
