# MP4 to English Subtitles with Evaluation

This project takes an `.mp4` video, transcribes its audio into **English subtitles**, and evaluates the generated subtitles by comparing them against a reference `.srt` file.

---

## Features

- 🎙 Extracts audio from `.mp4` video
- 🔤 Transcribes and translates audio to English using OpenAI’s Whisper
- 📄 Generates `.srt` subtitle file
- 📊 Compares with a reference subtitle using:
  - Word Error Rate (WER)
  - Character Error Rate (CER)
  - BLEU Score
  - Normalized WER (lowercased, punctuation-free, whitespace-normalized)

---

## Technologies & Libraries

- `whisper` — OpenAI’s Whisper speech-to-text model
- `moviepy` — For audio extraction from video
- `srt` — Subtitle parsing and composition
- `jiwer` — Word & character error metrics
- `nltk` — BLEU score calculation
- `ffmpeg` — Required backend tool (automatically used by `moviepy`)

---

## Setup Instructions

1. **Install Python Dependencies**

```bash
pip install openai-whisper moviepy srt jiwer nltk
