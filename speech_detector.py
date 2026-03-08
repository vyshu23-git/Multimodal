import sounddevice as sd
import soundfile as sf
from faster_whisper import WhisperModel
from transformers import pipeline

# ───────── CONFIG ─────────
SAMPLERATE    = 16000
DURATION      = 3
AUDIO_FILE    = "voice.wav"
WHISPER_MODEL = "tiny"
EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"

# ───────── LOAD MODELS ─────────
print("Loading Whisper model...")
whisper_model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8_float32")
print("Whisper model ready.")

print("Loading emotion model...")
emotion_model = pipeline("text-classification", model=EMOTION_MODEL, top_k=1)
print("Emotion model ready.\n")

# ───────── RECORD AUDIO ─────────
def record_audio():
    print(f"\n🎙️  Recording for {DURATION}s — speak now...")
    audio = sd.rec(int(DURATION * SAMPLERATE), samplerate=SAMPLERATE, channels=1, dtype="float32")
    sd.wait()
    sf.write(AUDIO_FILE, audio, SAMPLERATE)
    print(f"✅  Audio saved → {AUDIO_FILE}")
    return AUDIO_FILE

# ───────── SPEECH → TEXT ─────────
def transcribe(filepath):
    print("\n📝  Transcribing...")
    segments, _ = whisper_model.transcribe(filepath, beam_size=5, vad_filter=True)
    text = " ".join(segment.text.strip() for segment in segments)
    return text.strip()

# ───────── EMOTION DETECTION ─────────
def detect_emotion(text):
    result     = emotion_model(text)
    emotion    = result[0][0]["label"]
    confidence = result[0][0]["score"]
    print("\n-------------------------------")
    print(f"  💬  Text    : {text}")
    print(f"  🎭  Emotion : {emotion}")
    print(f"  📊  Score   : {confidence:.1%}")
    print("-------------------------------")

# ───────── MAIN ─────────
def main():
    while True:
        print("\n==  Emotion Detector  ==")
        print("  1. Voice input")
        print("  2. Text  input")
        print("  3. Exit")
        choice = input("Choose [1/2/3]: ").strip()

        if choice == "1":
            text = transcribe(record_audio())
            if not text:
                print("⚠️  No speech detected.")
                continue
            detect_emotion(text)

        elif choice == "2":
            text = input("\n✏️  Enter text: ").strip()
            if not text:
                print("⚠️  No text entered.")
                continue
            detect_emotion(text)

        elif choice == "3":
            print("👋  Goodbye.")
            break

        else:
            print("❌  Invalid option — enter 1, 2, or 3.")

if __name__ == "__main__":
    main()