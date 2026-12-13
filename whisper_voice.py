import os
import asyncio
import tempfile
import numpy as np
import sounddevice as sd
import subprocess
import edge_tts
from faster_whisper import WhisperModel

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
import pygame

# ---------- SETTINGS ----------
LANGUAGE = "ne"          # "ne" = Nepali, "en" = English, None = auto-detect
MODEL_SIZE = "large"     # Nepali needs small or bigger (try "medium" for better accuracy)
SAMPLE_RATE = 16000
OUTPUT_FILE = "transcript.txt"

NEPALI_VOICE = "ne-NP-HemkalaNeural"   # female. Male option: "ne-NP-SagarNeural"
# ------------------------------

print("Loading Whisper model (first run downloads it)...")
model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")
pygame.mixer.init()


def record():
    input("\nPress Enter to start recording (Ctrl+C to quit)...")
    frames = []

    def callback(indata, frame_count, time_info, status):
        frames.append(indata.copy())

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1,
                        dtype="float32", callback=callback):
        input("Recording... press Enter to stop.")

    if not frames:
        return None
    return np.concatenate(frames).flatten()


def transcribe(audio):
    peak = np.abs(audio).max()
    if peak > 0:
        audio = audio / peak * 0.9   # normalize volume

    segments, info = model.transcribe(
        audio,
        language=LANGUAGE,
        beam_size=5,
        vad_filter=True,                    # skip silence and noise
        condition_on_previous_text=False,   # avoids repeated/hallucinated text
        temperature=0.0,
    )
    return " ".join(seg.text.strip() for seg in segments).strip()


def speak_nepali(text):
    path = os.path.join(tempfile.gettempdir(), "nepali_tts.mp3")
    asyncio.run(edge_tts.Communicate(text, NEPALI_VOICE).save(path))
    pygame.mixer.music.load(path)
    pygame.mixer.music.play()
    while pygame.mixer.music.get_busy():
        pygame.time.wait(100)
    pygame.mixer.music.unload()


def speak_windows(text):
    safe = text.replace("'", "''")
    cmd = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$s.Speak('{safe}')"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", cmd])


def speak(text):
    try:
        if LANGUAGE == "ne":
            speak_nepali(text)
        else:
            speak_windows(text)
    except Exception as e:
        print(f"(Could not speak: {e})")


def main():
    try:
        while True:
            audio = record()
            if audio is None:
                continue

            text = transcribe(audio)
            if not text:
                print("Didn't catch anything, try again.")
                continue

            print(f"\nYou said: {text}")

            with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
                f.write(text + "\n")

            speak(text)
    except KeyboardInterrupt:
        print("\nBye!")


if __name__ == "__main__":
    main()