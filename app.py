import streamlit as st
import librosa
import numpy as np
from pydub import AudioSegment
import os
import tempfile
import requests
import whisper
from random import choice

# ------------------- CONFIG -------------------
OLLAMA_MODEL = "llama2"
WHISPER_MODEL = "base"
MIN_WORDS = 50

st.set_page_config(
    page_title="70-Second Song Roast",
    page_icon="fire",
    layout="centered",
)

# ------------------- HELPERS -------------------
def clip_70s(in_path: str) -> str:

    # Force pydub to use Chocolatey ffmpeg/ffprobe
    AudioSegment.converter = r"C:\ProgramData\chocolatey\bin\ffmpeg.exe"
    AudioSegment.ffmpeg = r"C:\ProgramData\chocolatey\bin\ffmpeg.exe"
    AudioSegment.ffprobe = r"C:\ProgramData\chocolatey\bin\ffprobe.exe"

    try:
        audio = AudioSegment.from_file(in_path, format="mp3")
        out_path = "clip.mp3"
        audio[:70_000].export(out_path, format="mp3")
        return out_path
    except Exception as e:
        st.error(f"Audio failed: {e}")
        st.info("FFmpeg should be at C:\\ProgramData\\chocolatey\\bin")
        st.stop()


def transcribe(audio_path: str) -> str:
    try:
        model = whisper.load_model(WHISPER_MODEL)
        result = model.transcribe(audio_path, language="en", fp16=False)
        return result["text"].strip()
    except Exception as e:
        return f"(Transcription failed: {e})"


def extract_features(audio_path: str) -> dict:
    y, sr = librosa.load(audio_path, duration=70)

    # ---- TEMPO: Avoid round() on NumPy types entirely ----
    tempo_arr, _ = librosa.beat.beat_track(y=y, sr=sr)
    tempo_float = float(tempo_arr[0])
    tempo_str = f"{tempo_float:.1f}"
    tempo_final = float(tempo_str)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)

    return {
        "tempo": tempo_final,
        "mfcc": np.mean(mfcc, axis=1)[:5].tolist(),
        "chroma": np.mean(chroma, axis=1)[:5].tolist(),
        "contrast": np.mean(contrast, axis=1)[:5].tolist(),
    }

def count_words(text: str) -> int:

    return len(text.strip().split())


def ollama_generate(prompt: str) -> str:
    try:
        r = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
            timeout=180,
        )
        r.raise_for_status()
        return r.json()["response"].strip()
    except Exception as e:
        return f"Ollama error: {e}"


def build_prompt(features: dict, lyrics: str) -> str:
    openers = [
        "Alright, dropping the needle on this one...",
        "Let’s see what we’re working with here...",
        "Hold up, is this giving main character energy?",
        "Okay, 70 seconds in—let’s talk.",
    ]
    opener = choice(openers)

    return f"""
{opener}

You’re a TikTok music critic with 2M followers. Write a **minimum 50-word** roast/review of the first 70 seconds.
Keep it raw, casual, funny, emoji-heavy. No lists. End with a **X.X/10** score.

Stats:
- BPM: {features['tempo']}
- Vibe: {features['mfcc']}
- Chords: {features['chroma']}
- Texture: {features['contrast']}

Lyrics: \"{lyrics or "(pure instrumental vibes)"}\"

Go. Don’t stop until you hit 50+ words.
"""



# ------------------- UI -------------------
st.title("70-Second Song Roast")

st.caption("Upload any track. I’ll roast the first 70 seconds like a real human.")

uploaded = st.file_uploader("MP3 / WAV", type=["mp3", "wav"], help="Max 200 MB")

if uploaded:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp:
        tmp.write(uploaded.read())
        full_path = tmp.name

    clip_path = clip_70s(full_path)
    st.audio(clip_path)
    st.caption("First 70 seconds")

    with st.spinner("Pulling lyrics..."):
        lyrics = transcribe(clip_path)
        st.caption(f"**Lyrics:** \"{lyrics or '(no vocals)'}\"")

    with st.spinner("Scanning the waveform..."):
        feats = extract_features(clip_path)

    with st.spinner("Cooking the roast..."):
        review = ollama_generate(build_prompt(feats, lyrics))

        while count_words(review) < MIN_WORDS:
            extra = ollama_generate("Keep going. Add more flavor. Still under 50 words.")
            review += "\n" + extra

        st.subheader("Your Roast")
        st.markdown(f"*{review}*")

    # Cleanup
    for p in [full_path, clip_path]:
        if os.path.exists(p):
            os.remove(p)

else:
    st.info("Drop a banger above. I dare you.")

st.markdown("---")
st.caption("Powered by **Ollama**, **Whisper**, **Librosa** – all local, all free.")