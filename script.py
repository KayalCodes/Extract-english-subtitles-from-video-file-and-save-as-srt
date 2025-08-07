import os
import whisper
import moviepy as mp
import srt
import datetime
from jiwer import wer, cer, Compose, RemovePunctuation, ToLowerCase, RemoveWhiteSpace
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction


def extract_audio(mp4_path):
    print("🔄 Extracting audio from video...")
    clip = mp.VideoFileClip(mp4_path)
    audio_path = "temp_audio.wav"
    clip.audio.write_audiofile(audio_path)
    return audio_path


def transcribe_audio_to_srt(audio_path, srt_path="output_subtitles.srt"):
    print("🔍 Loading Whisper model...")
    model = whisper.load_model("base")
    print("✅ Model loaded. Transcribing and translating audio...")

    result = model.transcribe(audio_path, task="translate")  # Always translates to English

    subtitles = []
    for i, segment in enumerate(result["segments"]):
        start = segment["start"]
        end = segment["end"]
        content = segment["text"].strip()
        sub = srt.Subtitle(index=i+1, start=datetime.timedelta(seconds=start),
                           end=datetime.timedelta(seconds=end),
                           content=content)
        subtitles.append(sub)

    with open(srt_path, "w", encoding="utf-8") as f:
        f.write(srt.compose(subtitles))

    print(f"✅ SRT file saved as: {srt_path}")


def load_srt_text(srt_path):
    with open(srt_path, "r", encoding="utf-8") as f:
        subs = list(srt.parse(f.read()))
        full_text = " ".join([sub.content.strip() for sub in subs])
    return full_text


def calculate_bleu(ref_text, hyp_text):
    smoothie = SmoothingFunction().method4
    ref_tokens = ref_text.split()
    hyp_tokens = hyp_text.split()
    score = sentence_bleu([ref_tokens], hyp_tokens, smoothing_function=smoothie)
    return score * 100


def compare_srt(reference_srt, hypothesis_srt):
    print("\n🔍 Comparing: ")
    print(f"- Reference: {reference_srt}")
    print(f"- Hypothesis: {hypothesis_srt}")

    ref_text = load_srt_text(reference_srt)
    hyp_text = load_srt_text(hypothesis_srt)

    print("\n📊 === Raw Text Evaluation ===")
    print("WER:", wer(ref_text, hyp_text))
    print("CER:", cer(ref_text, hyp_text))
    print("BLEU Score:", calculate_bleu(ref_text, hyp_text))

    print("\n📊 === Normalized Evaluation ===")
    transformation = Compose([
        RemovePunctuation(),
        ToLowerCase(),
        RemoveWhiteSpace()
    ])

    ref_norm = transformation(ref_text)
    hyp_norm = transformation(hyp_text)
    print("Normalized WER:", wer(ref_norm, hyp_norm))


# === Main flow ===
mp4_file = "PORTUGUESE CHANNEL 62.mp4" # Input video file
reference_file = "original.srt"          # Reference subtitle file
generated_file = "output_subtitles.srt" # Where output will be saved

print("🔄 Starting full transcription pipeline...")
audio_file = extract_audio(mp4_file)
transcribe_audio_to_srt(audio_file, generated_file)
compare_srt(reference_file, generated_file)

# Cleanup
os.remove(audio_file)