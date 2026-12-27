"""Narration: one WAV per beat, cached by a hash of voice, speed and spoken text."""
import hashlib
import re
from pathlib import Path

import numpy as np
import soundfile as sf

CACHE = Path.home() / ".cache/ai-engineering-videos"
RATE = 24_000

# Written form -> spoken form. Captions keep the written form.
SAY = {
    r"\bRoPE\b": "rope",
    r"\bsoftmax\b": "soft max",
    r"\bSoftmax\b": "Soft max",
    r"\bLLM(s?)\b": r"L L M\1",
    r"\bGQA\b": "G Q A",
    r"\bKV\b": "K V",
    r"\bBPE\b": "B P E",
    r"\bJSON\b": "Jason",
    r"\bpretraining\b": "pre-training",
    r"\bRLHF\b": "R L H F",
    r"\bDPO\b": "D P O",
    r"\bSDK\b": "S D K",
    r"\bGPU\b": "G P U",
    r"\bSmolLM2\b": "Smol L M two",
    r"\bDeepSeek-V3\b": "Deep Seek V three",
    r"\bRAG\b": "rag",
    r"\bRRF\b": "R R F",
    r"\bHNSW\b": "H N S W",
    r"\bMRR\b": "M R R",
    r"\bnDCG\b": "N D C G",
    r"\bIDF\b": "I D F",
    r"\bOCR\b": "O C R",
    r"\bMTEB\b": "M T E B",
    r"\bBM25\b": "B M twenty-five",
    r"\befSearch\b": "E F search",
    r"\bpgvector\b": "P G vector",
    r"\bGraphRAG\b": "graph rag",
    r"\bE10(4[234])\b": lambda m: "E ten " + {"42": "forty-two", "43": "forty-three", "44": "forty-four"}[m[1]],
    r"\bE2210\b": "E twenty-two ten",
    r"\bMCP\b": "M C P",
    r"\bRouteLLM\b": "Route L L M",
    r"\bOWASP\b": "oh-wasp",
    r"\bCaMeL\b": "camel",
    r"\bsafetensors\b": "safe tensors",
    r"\bevilcorp\b": "evil corp",
    r"\bA2A\b": "A to A",
    r"\bHTTP\b": "H T T P",
    r"\bReAct\b": "ree-act",
    r"\bA100\b": "A one hundred",
    r"\bA101\b": "A one oh one",
    r"\bZ9\b": "Z nine",
    r"\brobots\.txt\b": "robots dot T X T",
    r"\bllms\.txt\b": "L L M s dot T X T",
    r"\bOAuth\b": "oh-auth",
    r"\bGPTBot\b": "G P T bot",
    r"\bOAI-SearchBot\b": "O A I search bot",
    r"\bChatGPT-User\b": "Chat G P T user",
    r"\bClaudeBot\b": "Claude bot",
    r"\bRFC 9309\b": "R F C ninety-three oh nine",
    r"\bIETF\b": "I E T F",
    r"\b304\b": "three oh four",
    r"\b404\b": "four oh four",
    r"\b429\b": "four twenty-nine",
    r"\b503\b": "five oh three",
    r"\bPython 3\.12\b": "Python three point twelve",
    r"\b([Ee])val(s?)\b": r"\1e-val\2",
    r"\bMcNemar\b": "Mack Nemar",
    r"\bTPR\b": "T P R",
    r"\bTNR\b": "T N R",
    r"\bSQL\b": "sequel",
    r"\bCORE-Bench\b": "core bench",
    r"\bChatGPT\b(?!-)": "Chat G P T",
    r"\bGPT-4\b": "G P T four",
    r"\bA/B\b": "A B",
    r"\bUX\b": "U X",
    r"\bID\b": "I D",
    r"\bp50\b": "P fifty",
    r"\bp95\b": "P ninety-five",
    r"\bDoorDash\b": "Door Dash",
    r"\bOpenTelemetry\b": "Open Telemetry",
    r"\bManus\b": "Mah-nus",
    r"\bH100\b": "H one hundred",
    r"\b8B\b": "eight B",
    r"\bvLLM\b": "V L L M",
    r"\bSGLang\b": "S G Lang",
    r"\bllama\.cpp\b": "llama C P P",
    r"\bOllama\b": "Oh-llama",
    r"\bGGUF\b": "G G U F",
    r"\bGPTQ\b": "G P T Q",
    r"\bAWQ\b": "A W Q",
    r"\bclaude-sonnet-5-6\b": "Claude Sonnet five six",
    r"\bQLoRA\b": "Q Lora",
    r"\bLoRA\b": "Lora",
    r"\bNF4\b": "N F four",
    r"\bGRPO\b": "G R P O",
    r"\bMETR\b": "meter",
    r"\bA1234\b": "A one two three four",
    r"\bJWT\b": "J W T",
    r"\bscrypt\b": "ess crypt",
    r"\bSHA-256\b": "shah two fifty-six",
    r"\bRedis\b": "Reddiss",
    r"\bWebSockets\b": "web sockets",
    r"\bp99\b": "P ninety-nine",
    r"\b20([12])(?=: s|: a|, a)": lambda m: "two oh " + {"1": "one", "2": "two"}[m[1]],
    r"\b40([13])\b": lambda m: "four oh " + {"1": "one", "3": "three"}[m[1]],
    r"\b412\b": "four twelve",
    r"\border 1001\b": "order one thousand and one",
    r"\bto 1002\b": "to one thousand and two",
    r"\bLangfuse\b": "Lang fuse",
    r"\bLlamaIndex\b": "Llama Index",
    r"\bLiteLLM\b": "Light L L M",
    r"\bDSPy\b": "D S Pie",
    r"\bDBOS\b": "D B O S",
    r"\bADK\b": "A D K",
    r"\bPydantic\b": "Pie-dantic",
    r"\bCrewAI\b": "Crew A I",
    r"\bAutoGen\b": "Auto Gen",
    r"\bSQLite\b": "sequel light",
    r"\bMiniLM\b": "Mini L M",
    r"\bQ&A\b": "Q and A",
    r"\bQwen\b": "Kwen",
    r"\bA1001\b": "A one thousand and one",
    r"\bGPT-2\b": "G P T two",
    r"\bSHAP\b": "shap",
    r"\bShapley\b": "Shaplee",
}
_model = None


def spoken(text: str) -> str:
    text = text.replace("|", "")                     # reveal marks, see cues.py
    for pattern, repl in SAY.items():
        text = re.sub(pattern, repl, text)
    return text


def synth(text: str, voice: str, speed: float = 1.0) -> Path:
    global _model
    text = spoken(text)
    key = hashlib.sha256(f"v1|{voice}|{speed}|{text}".encode()).hexdigest()[:20]
    out = CACHE / "audio" / f"{key}.wav"
    if out.exists():
        return out
    if _model is None:
        from kokoro_onnx import Kokoro
        _model = Kokoro(str(CACHE / "model/kokoro-v1.0.onnx"), str(CACHE / "model/voices-v1.0.bin"))
    lang = "en-gb" if voice.startswith("b") else "en-us"
    audio, rate = _model.create(text, voice=voice, speed=speed, lang=lang)
    assert rate == RATE
    loud = np.flatnonzero(np.abs(audio) > 0.01)      # trim silence at both ends
    audio = audio[max(0, loud[0] - 1200): loud[-1] + 2400]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.wav")
    sf.write(tmp, audio, rate)
    tmp.rename(out)
    return out


if __name__ == "__main__":                            # python tts.py <lesson.py>: generate all narration
    import runpy
    import sys
    lesson = runpy.run_path(sys.argv[1])
    for ch in lesson["CHAPTERS"]:
        print(ch["id"], round(sum(sf.info(synth(b, lesson["VOICE"])).duration for b in ch["beats"])), "s", flush=True)
