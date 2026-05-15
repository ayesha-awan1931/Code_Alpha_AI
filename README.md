# CodeAlpha AI Internship — All 4 Tasks

> **Python 3.10+** required for all tasks.

---

## Project Structure

```
codealpha_ai/
├── task1_translation/
│   ├── translation_tool.py        # Tkinter GUI translation app
│   └── requirements.txt
├── task2_chatbot/
│   ├── faq_chatbot.py             # NLP FAQ chatbot with Tkinter UI
│   └── requirements.txt
├── task3_music/
│   ├── music_generation.py        # LSTM music generation → MIDI
│   └── requirements.txt
└── task4_object_detection/
    ├── object_detection_tracking.py  # YOLOv8 + ByteTrack real-time
    └── requirements.txt
```

---

## Task 1 — Language Translation Tool

**Libraries:** `deep-translator`, `gtts` (optional), `pygame` (optional)

```bash
cd task1_translation
pip install -r requirements.txt
python translation_tool.py
```

**Features**
- 50+ languages via Google Translate (free, no API key)
- Swap source ⇄ target languages + swap text content
- Copy-to-clipboard button
- Text-to-speech (gTTS + pygame) with graceful fallback
- Character counter, threaded translation (no UI freeze)

---

## Task 2 — FAQ Chatbot

**Libraries:** `nltk`, `scikit-learn`

```bash
cd task2_chatbot
pip install -r requirements.txt
python faq_chatbot.py
```

**Features**
- NLTK preprocessing: tokenise → remove stop-words → lemmatise
- TF-IDF vectorisation + cosine similarity matching
- Pure-Python fallback (no sklearn needed)
- 25+ FAQs covering CodeAlpha, AI concepts, Python libraries
- Chat UI: dark terminal aesthetic, Enter-to-send, `help` command

---

## Task 3 — AI Music Generation

**Libraries:** `music21`, `tensorflow`, `numpy`

```bash
cd task3_music
pip install -r requirements.txt

# Train + generate using built-in seed data (no MIDI files needed)
python music_generation.py

# Use your own MIDI files
python music_generation.py --midi_dir ./my_midi_files --epochs 50

# Load a saved model and just generate
python music_generation.py --load_model_path music_model.keras --generate 200
```

**Key flags**

| Flag | Default | Description |
|------|---------|-------------|
| `--midi_dir` | None | Folder with MIDI training files |
| `--epochs` | 30 | Training epochs |
| `--seq_len` | 32 | Input sequence length |
| `--generate` | 128 | Notes to generate |
| `--temp` | 0.9 | Sampling temperature (higher = more random) |
| `--out` | generated_music.mid | Output MIDI filename |

**Output:** `generated_music.mid` — open with VLC, GarageBand, MuseScore, etc.

---

## Task 4 — Object Detection & Tracking

**Libraries:** `ultralytics` (YOLOv8), `opencv-python`

```bash
cd task4_object_detection
pip install -r requirements.txt

# Webcam
python object_detection_tracking.py

# Video file
python object_detection_tracking.py --source path/to/video.mp4

# Save output
python object_detection_tracking.py --source video.mp4 --save output.mp4

# Larger model for better accuracy
python object_detection_tracking.py --model yolov8m.pt
```

**Keyboard shortcuts** (when window is focused)

| Key | Action |
|-----|--------|
| `Q` / `ESC` | Quit |
| `P` | Pause / Resume |
| `S` | Save screenshot |

**Features**
- YOLOv8n (nano, fast) by default — auto-downloaded on first run
- ByteTrack persistent object tracking (unique IDs across frames)
- Coloured bounding boxes per class, confidence score overlay
- Live FPS counter + per-class detection counts
- GPU (CUDA/MPS) support via `--device 0`

---

## Quick Install (all tasks)

```bash
pip install deep-translator gtts pygame \
            nltk scikit-learn \
            music21 tensorflow numpy \
            ultralytics opencv-python
```
