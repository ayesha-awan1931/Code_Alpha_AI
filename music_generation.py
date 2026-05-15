"""
CodeAlpha AI Internship — Task 3: Music Generation with AI
===========================================================
Architecture
  • Loads MIDI files from a folder (or uses built-in seed notes).
  • Parses notes/chords with music21.
  • Trains a two-layer LSTM on note sequences.
  • Generates a new sequence and saves it as a MIDI file.
  • Optionally converts to WAV with FluidSynth (if available).

Install dependencies:
    pip install music21 tensorflow numpy

Optional (WAV export):
    pip install midi2audio
    # also install FluidSynth: https://www.fluidsynth.org

Usage:
    # Train and generate (uses built-in seed data if no MIDI folder supplied)
    python music_generation.py

    # Use your own MIDI files
    python music_generation.py --midi_dir ./midi_files --epochs 50
"""

import argparse
import os
import random
import pickle
from pathlib import Path

import numpy as np

# ── music21 ───────────────────────────────────────────────────────────────────
try:
    from music21 import (
        converter, instrument, note, chord, stream, environment
    )
    # suppress music21 startup messages
    us = environment.UserSettings()
    us["warnings"] = 0
    MUSIC21_OK = True
except ImportError:
    raise SystemExit("music21 not installed.\nRun:  pip install music21")

# ── TensorFlow / Keras ────────────────────────────────────────────────────────
try:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import tensorflow as tf
    from tensorflow.keras.models     import Sequential, load_model
    from tensorflow.keras.layers     import LSTM, Dense, Dropout, BatchNormalization
    from tensorflow.keras.callbacks  import ModelCheckpoint, EarlyStopping
    TF_OK = True
except ImportError:
    raise SystemExit("TensorFlow not installed.\nRun:  pip install tensorflow")


# ─────────────────────────────────────────────────────────────────────────────
#  Built-in seed notes (used when no MIDI folder is provided)
# ─────────────────────────────────────────────────────────────────────────────
SEED_NOTES = [
    # C major scale fragments + simple melody + chords
    "C4","E4","G4","C4","D4","F4","A4","D4",
    "E4","G4","B4","E4","F4","A4","C5","F4",
    "G4","B4","D5","G4","A4","C5","E5","A4",
    "C4.E4.G4","D4.F4.A4","E4.G4.B4","F4.A4.C5",
    "C4","E4","G4","B4","C5","B4","A4","G4",
    "F4","E4","D4","C4","B3","A3","G3","C4",
    "G3","B3","D4","F4","G4","F4","E4","D4",
    "C4","D4","E4","F4","G4","A4","B4","C5",
    "C4.E4.G4","G3.B3.D4","A3.C4.E4","F3.A3.C4",
    "E4","F4","G4","A4","G4","F4","E4","D4",
    "C4","E4","G4","C5","E5","C5","G4","E4",
] * 6   # repeat to give the model enough training data


# ─────────────────────────────────────────────────────────────────────────────
#  MIDI parsing
# ─────────────────────────────────────────────────────────────────────────────
def parse_midi_folder(folder: str) -> list[str]:
    """Extract note/chord strings from all MIDI files in *folder*."""
    notes_all = []
    midi_files = list(Path(folder).glob("**/*.mid")) + \
                 list(Path(folder).glob("**/*.midi"))
    if not midi_files:
        print(f"  ⚠  No MIDI files found in '{folder}'. Using built-in seed data.")
        return SEED_NOTES[:]

    for path in midi_files:
        print(f"  Parsing: {path.name}")
        try:
            midi   = converter.parse(str(path))
            parts  = instrument.partitionByInstrument(midi)
            elements = parts.parts[0].recurse() if parts else midi.flat.notes
            for el in elements:
                if isinstance(el, note.Note):
                    notes_all.append(str(el.pitch))
                elif isinstance(el, chord.Chord):
                    notes_all.append(".".join(str(n) for n in el.normalOrder))
        except Exception as exc:
            print(f"    ✗ Could not parse {path.name}: {exc}")

    return notes_all if notes_all else SEED_NOTES[:]


# ─────────────────────────────────────────────────────────────────────────────
#  Sequence preparation
# ─────────────────────────────────────────────────────────────────────────────
def prepare_sequences(notes: list[str], seq_len: int = 32):
    """Convert note list → (X, y) training arrays + vocabulary mappings."""
    vocab      = sorted(set(notes))
    note2int   = {n: i for i, n in enumerate(vocab)}
    int2note   = {i: n for n, i in note2int.items()}
    n_vocab    = len(vocab)

    X_raw, y_raw = [], []
    for i in range(len(notes) - seq_len):
        seq_in  = notes[i : i + seq_len]
        seq_out = notes[i + seq_len]
        X_raw.append([note2int[n] for n in seq_in])
        y_raw.append(note2int[seq_out])

    n_patterns = len(X_raw)
    X = np.reshape(X_raw, (n_patterns, seq_len, 1)) / float(n_vocab)
    y = tf.keras.utils.to_categorical(y_raw, num_classes=n_vocab)
    return X, y, note2int, int2note, n_vocab


# ─────────────────────────────────────────────────────────────────────────────
#  Model
# ─────────────────────────────────────────────────────────────────────────────
def build_model(seq_len: int, n_vocab: int) -> Sequential:
    model = Sequential([
        LSTM(256, input_shape=(seq_len, 1), return_sequences=True),
        Dropout(0.3),
        BatchNormalization(),
        LSTM(256),
        Dropout(0.3),
        BatchNormalization(),
        Dense(128, activation="relu"),
        Dropout(0.3),
        Dense(n_vocab, activation="softmax"),
    ])
    model.compile(loss="categorical_crossentropy",
                  optimizer="adam", metrics=["accuracy"])
    model.summary()
    return model


# ─────────────────────────────────────────────────────────────────────────────
#  Generation
# ─────────────────────────────────────────────────────────────────────────────
def generate_notes(model, seed: list[int], int2note: dict,
                   n_vocab: int, n_generate: int = 128,
                   temperature: float = 1.0) -> list[str]:
    """Sample *n_generate* notes from the model starting with *seed*."""
    pattern = list(seed)
    output  = []
    for _ in range(n_generate):
        inp  = np.reshape(pattern, (1, len(pattern), 1)) / float(n_vocab)
        pred = model.predict(inp, verbose=0)[0].astype("float64")

        # temperature scaling
        pred = np.log(pred + 1e-8) / temperature
        pred = np.exp(pred) / np.sum(np.exp(pred))

        idx  = np.random.choice(len(pred), p=pred)
        output.append(int2note[idx])
        pattern.append(idx)
        pattern = pattern[1:]
    return output


# ─────────────────────────────────────────────────────────────────────────────
#  MIDI creation
# ─────────────────────────────────────────────────────────────────────────────
def create_midi(note_list: list[str], out_path: str = "generated_music.mid",
                bpm: int = 120):
    """Convert a list of note/chord strings into a MIDI file."""
    midi_stream = stream.Stream()
    midi_stream.append(instrument.Piano())

    duration_map = {1: 0.5, 2: 1.0, 3: 1.5}   # simple rhythmic variety

    for i, pattern in enumerate(note_list):
        dur = duration_map.get(i % 3 + 1, 1.0)
        if "." in pattern:                     # chord
            pitches   = pattern.split(".")
            notes_obj = [note.Note(int(p)) for p in pitches]
            for n_obj in notes_obj:
                n_obj.storedInstrument = instrument.Piano()
            c = chord.Chord(notes_obj)
            c.duration.quarterLength = dur
            midi_stream.append(c)
        else:                                  # single note
            try:
                n_obj = note.Note(pattern)
            except Exception:
                n_obj = note.Note("C4")        # fallback
            n_obj.duration.quarterLength = dur
            n_obj.storedInstrument = instrument.Piano()
            midi_stream.append(n_obj)

    midi_stream.write("midi", fp=out_path)
    print(f"\n✅  MIDI saved → {out_path}")
    return out_path


# ─────────────────────────────────────────────────────────────────────────────
#  Optional WAV export
# ─────────────────────────────────────────────────────────────────────────────
def midi_to_wav(midi_path: str, wav_path: str = "generated_music.wav"):
    try:
        from midi2audio import FluidSynth
        FluidSynth().midi_to_audio(midi_path, wav_path)
        print(f"🔊  WAV saved  → {wav_path}")
    except ImportError:
        print("ℹ  midi2audio not installed — WAV export skipped.")
    except Exception as exc:
        print(f"⚠  WAV export failed: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="CodeAlpha Task 3 — AI Music Generation")
    parser.add_argument("--midi_dir",  default=None,
                        help="Folder containing MIDI training files")
    parser.add_argument("--epochs",    type=int, default=30,
                        help="Training epochs (default 30)")
    parser.add_argument("--seq_len",   type=int, default=32,
                        help="Input sequence length (default 32)")
    parser.add_argument("--generate",  type=int, default=128,
                        help="Notes to generate (default 128)")
    parser.add_argument("--temp",      type=float, default=0.9,
                        help="Sampling temperature (default 0.9)")
    parser.add_argument("--out",       default="generated_music.mid",
                        help="Output MIDI filename")
    parser.add_argument("--model_out", default="music_model.keras",
                        help="Saved model path")
    parser.add_argument("--load_model_path", default=None,
                        help="Load pre-trained model (skip training)")
    args = parser.parse_args()

    # ── 1. Load / parse notes ─────────────────────────────────────────────────
    print("\n🎵  CodeAlpha — AI Music Generation")
    print("=" * 50)
    if args.midi_dir:
        print(f"\n📂  Parsing MIDI files from: {args.midi_dir}")
        notes = parse_midi_folder(args.midi_dir)
    else:
        print("\n📝  Using built-in seed note sequences.")
        notes = SEED_NOTES[:]

    print(f"  Total notes/events : {len(notes)}")
    print(f"  Unique pitches      : {len(set(notes))}")

    # ── 2. Prepare sequences ──────────────────────────────────────────────────
    print("\n⚙️   Preparing training sequences …")
    X, y, note2int, int2note, n_vocab = prepare_sequences(notes, args.seq_len)
    print(f"  Training samples   : {len(X)}")
    print(f"  Vocabulary size    : {n_vocab}")

    # ── 3. Build / load model ─────────────────────────────────────────────────
    if args.load_model_path and Path(args.load_model_path).exists():
        print(f"\n🔄  Loading pre-trained model from {args.load_model_path}")
        model = load_model(args.load_model_path)
    else:
        print("\n🏗️   Building LSTM model …")
        model = build_model(args.seq_len, n_vocab)

        print(f"\n🚀  Training for {args.epochs} epochs …")
        ckpt = ModelCheckpoint(args.model_out, monitor="loss",
                               save_best_only=True, verbose=0)
        early = EarlyStopping(monitor="loss", patience=8, verbose=1)
        model.fit(X, y,
                  epochs=args.epochs,
                  batch_size=64,
                  callbacks=[ckpt, early],
                  verbose=1)
        print(f"  Model saved → {args.model_out}")

    # ── 4. Generate notes ─────────────────────────────────────────────────────
    print(f"\n🎼  Generating {args.generate} notes (temperature={args.temp}) …")
    start_idx = random.randint(0, len(X) - 1)
    seed_ints = [int(round(v * n_vocab)) for v in X[start_idx].flatten()]
    seed_ints = [min(max(v, 0), n_vocab - 1) for v in seed_ints]

    generated = generate_notes(model, seed_ints, int2note,
                                n_vocab, args.generate, args.temp)
    print(f"  Generated {len(generated)} notes.")

    # ── 5. Create MIDI ────────────────────────────────────────────────────────
    print("\n💾  Writing MIDI …")
    midi_path = create_midi(generated, args.out)

    # ── 6. (Optional) WAV export ──────────────────────────────────────────────
    wav_path = args.out.replace(".mid", ".wav")
    midi_to_wav(midi_path, wav_path)

    print("\n🎉  Done! Open the MIDI file with any music player or DAW.")


if __name__ == "__main__":
    main()
