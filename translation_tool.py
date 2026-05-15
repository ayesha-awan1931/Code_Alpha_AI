"""
CodeAlpha AI Internship — Task 1: Language Translation Tool
============================================================
Uses deep_translator (free, no API key needed) + Tkinter GUI.

Install dependencies:
    pip install deep-translator gtts pygame

Run:
    python translation_tool.py
"""

import tkinter as tk
from tkinter import ttk, messagebox
import threading

# ── optional TTS deps (graceful fallback if absent) ──────────────────────────
try:
    from gtts import gTTS
    import pygame
    import tempfile, os
    TTS_AVAILABLE = True
except ImportError:
    TTS_AVAILABLE = False

# ── translation backend ───────────────────────────────────────────────────────
try:
    from deep_translator import GoogleTranslator
except ImportError:
    raise SystemExit(
        "deep-translator not installed.\n"
        "Run:  pip install deep-translator"
    )

# ── language map (display name → ISO code) ───────────────────────────────────
LANGUAGES = {
    "Auto Detect":  "auto",
    "Afrikaans":    "af",
    "Arabic":       "ar",
    "Bengali":      "bn",
    "Chinese (Simplified)": "zh-CN",
    "Chinese (Traditional)": "zh-TW",
    "Czech":        "cs",
    "Danish":       "da",
    "Dutch":        "nl",
    "English":      "en",
    "Finnish":      "fi",
    "French":       "fr",
    "German":       "de",
    "Greek":        "el",
    "Gujarati":     "gu",
    "Hebrew":       "iw",
    "Hindi":        "hi",
    "Hungarian":    "hu",
    "Indonesian":   "id",
    "Italian":      "it",
    "Japanese":     "ja",
    "Kannada":      "kn",
    "Korean":       "ko",
    "Malay":        "ms",
    "Marathi":      "mr",
    "Nepali":       "ne",
    "Norwegian":    "no",
    "Persian":      "fa",
    "Polish":       "pl",
    "Portuguese":   "pt",
    "Punjabi":      "pa",
    "Romanian":     "ro",
    "Russian":      "ru",
    "Serbian":      "sr",
    "Sinhala":      "si",
    "Slovak":       "sk",
    "Spanish":      "es",
    "Swahili":      "sw",
    "Swedish":      "sv",
    "Tamil":        "ta",
    "Telugu":       "te",
    "Thai":         "th",
    "Turkish":      "tr",
    "Ukrainian":    "uk",
    "Urdu":         "ur",
    "Vietnamese":   "vi",
    "Welsh":        "cy",
}

LANG_NAMES = list(LANGUAGES.keys())


# ─────────────────────────────────────────────────────────────────────────────
class TranslationApp(tk.Tk):
    # ── colours / fonts ───────────────────────────────────────────────────────
    BG      = "#0f1117"
    PANEL   = "#1a1d27"
    ACCENT  = "#4f8ef7"
    TEXT    = "#e8eaf0"
    MUTED   = "#6b7280"
    SUCCESS = "#34d399"
    FONT_H  = ("Helvetica", 22, "bold")
    FONT_LB = ("Helvetica", 11)
    FONT_TX = ("Helvetica", 13)
    FONT_SM = ("Helvetica", 10)

    def __init__(self):
        super().__init__()
        self.title("CodeAlpha — Language Translator")
        self.configure(bg=self.BG)
        self.resizable(True, True)
        self.geometry("900x640")
        self._build_ui()

    # ── UI construction ───────────────────────────────────────────────────────
    def _build_ui(self):
        # header
        hdr = tk.Frame(self, bg=self.BG, pady=18)
        hdr.pack(fill="x")
        tk.Label(hdr, text="🌐  Language Translator",
                 font=self.FONT_H, bg=self.BG, fg=self.ACCENT).pack()
        tk.Label(hdr, text="Powered by Google Translate · CodeAlpha AI Task 1",
                 font=self.FONT_SM, bg=self.BG, fg=self.MUTED).pack()

        # ── language selector row ─────────────────────────────────────────────
        sel = tk.Frame(self, bg=self.BG)
        sel.pack(fill="x", padx=40, pady=(0, 10))

        # source
        src_frm = tk.Frame(sel, bg=self.BG)
        src_frm.pack(side="left", expand=True, fill="x")
        tk.Label(src_frm, text="Source Language", font=self.FONT_LB,
                 bg=self.BG, fg=self.MUTED).pack(anchor="w")
        self.src_var = tk.StringVar(value="Auto Detect")
        self.src_cb  = ttk.Combobox(src_frm, textvariable=self.src_var,
                                    values=LANG_NAMES, state="readonly",
                                    font=self.FONT_TX, width=26)
        self.src_cb.pack(fill="x", pady=(4, 0))

        # swap button
        swap_frm = tk.Frame(sel, bg=self.BG, padx=14)
        swap_frm.pack(side="left")
        tk.Button(swap_frm, text="⇄", font=("Helvetica", 18),
                  bg=self.PANEL, fg=self.ACCENT, relief="flat",
                  activebackground=self.ACCENT, activeforeground=self.BG,
                  cursor="hand2", command=self._swap_langs).pack(pady=(22, 0))

        # target
        tgt_frm = tk.Frame(sel, bg=self.BG)
        tgt_frm.pack(side="left", expand=True, fill="x")
        tk.Label(tgt_frm, text="Target Language", font=self.FONT_LB,
                 bg=self.BG, fg=self.MUTED).pack(anchor="w")
        self.tgt_var = tk.StringVar(value="Urdu")
        self.tgt_cb  = ttk.Combobox(tgt_frm, textvariable=self.tgt_var,
                                    values=LANG_NAMES, state="readonly",
                                    font=self.FONT_TX, width=26)
        self.tgt_cb.pack(fill="x", pady=(4, 0))

        # ── text areas ────────────────────────────────────────────────────────
        txt_row = tk.Frame(self, bg=self.BG)
        txt_row.pack(fill="both", expand=True, padx=40, pady=(0, 10))

        # source text
        src_box = tk.Frame(txt_row, bg=self.PANEL, bd=0,
                           highlightthickness=1,
                           highlightbackground=self.MUTED)
        src_box.pack(side="left", fill="both", expand=True, padx=(0, 10))
        tk.Label(src_box, text="Enter text", font=self.FONT_SM,
                 bg=self.PANEL, fg=self.MUTED).pack(anchor="w", padx=10, pady=(8, 0))
        self.src_text = tk.Text(src_box, font=self.FONT_TX,
                                bg=self.PANEL, fg=self.TEXT,
                                insertbackground=self.ACCENT,
                                relief="flat", padx=10, pady=8,
                                wrap="word", height=14)
        self.src_text.pack(fill="both", expand=True)
        # char counter
        self.char_var = tk.StringVar(value="0 chars")
        tk.Label(src_box, textvariable=self.char_var, font=self.FONT_SM,
                 bg=self.PANEL, fg=self.MUTED, anchor="e").pack(fill="x", padx=10)
        self.src_text.bind("<KeyRelease>", self._update_char)

        # target text
        tgt_box = tk.Frame(txt_row, bg=self.PANEL, bd=0,
                           highlightthickness=1,
                           highlightbackground=self.MUTED)
        tgt_box.pack(side="left", fill="both", expand=True, padx=(10, 0))
        tk.Label(tgt_box, text="Translation", font=self.FONT_SM,
                 bg=self.PANEL, fg=self.MUTED).pack(anchor="w", padx=10, pady=(8, 0))
        self.tgt_text = tk.Text(tgt_box, font=self.FONT_TX,
                                bg=self.PANEL, fg=self.SUCCESS,
                                relief="flat", padx=10, pady=8,
                                wrap="word", height=14, state="disabled")
        self.tgt_text.pack(fill="both", expand=True)

        # ── action buttons ────────────────────────────────────────────────────
        btn_row = tk.Frame(self, bg=self.BG)
        btn_row.pack(pady=(0, 20))

        self._btn(btn_row, "🔄  Translate", self.ACCENT, self._translate_async).pack(
            side="left", padx=8)
        self._btn(btn_row, "📋  Copy", self.PANEL, self._copy_result).pack(
            side="left", padx=8)
        self._btn(btn_row, "🔊  Speak", self.PANEL, self._speak).pack(
            side="left", padx=8)
        self._btn(btn_row, "🗑  Clear", self.PANEL, self._clear).pack(
            side="left", padx=8)

        # status bar
        self.status_var = tk.StringVar(value="Ready")
        tk.Label(self, textvariable=self.status_var, font=self.FONT_SM,
                 bg=self.BG, fg=self.MUTED).pack(pady=(0, 8))

        # style comboboxes
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TCombobox",
                        fieldbackground=self.PANEL,
                        background=self.PANEL,
                        foreground=self.TEXT,
                        selectbackground=self.ACCENT,
                        selectforeground=self.BG)

    # ── helpers ───────────────────────────────────────────────────────────────
    @staticmethod
    def _btn(parent, label, bg, cmd):
        return tk.Button(parent, text=label, font=("Helvetica", 11, "bold"),
                         bg=bg, fg="#e8eaf0", relief="flat",
                         activebackground="#4f8ef7", activeforeground="#0f1117",
                         padx=18, pady=8, cursor="hand2", command=cmd)

    def _update_char(self, _event=None):
        n = len(self.src_text.get("1.0", "end-1c"))
        self.char_var.set(f"{n} chars")

    def _swap_langs(self):
        s, t = self.src_var.get(), self.tgt_var.get()
        if s == "Auto Detect":
            return
        self.src_var.set(t)
        self.tgt_var.set(s)
        # also swap text content
        src_txt = self.src_text.get("1.0", "end-1c")
        self.tgt_text.config(state="normal")
        tgt_txt = self.tgt_text.get("1.0", "end-1c")
        self.tgt_text.config(state="disabled")
        self.src_text.delete("1.0", "end")
        self.src_text.insert("1.0", tgt_txt)
        self._set_result(src_txt)

    def _clear(self):
        self.src_text.delete("1.0", "end")
        self._set_result("")
        self.status_var.set("Cleared")
        self._update_char()

    def _set_result(self, text):
        self.tgt_text.config(state="normal")
        self.tgt_text.delete("1.0", "end")
        self.tgt_text.insert("1.0", text)
        self.tgt_text.config(state="disabled")

    def _copy_result(self):
        result = self.tgt_text.get("1.0", "end-1c").strip()
        if result:
            self.clipboard_clear()
            self.clipboard_append(result)
            self.status_var.set("✅  Copied to clipboard!")
        else:
            self.status_var.set("Nothing to copy yet.")

    # ── translation ───────────────────────────────────────────────────────────
    def _translate_async(self):
        text = self.src_text.get("1.0", "end-1c").strip()
        if not text:
            messagebox.showwarning("Empty Input", "Please enter some text to translate.")
            return
        self.status_var.set("Translating…")
        threading.Thread(target=self._do_translate, args=(text,), daemon=True).start()

    def _do_translate(self, text):
        try:
            src_code = LANGUAGES[self.src_var.get()]
            tgt_code = LANGUAGES[self.tgt_var.get()]
            if tgt_code == "auto":
                self.after(0, lambda: self.status_var.set(
                    "⚠  Please select a valid Target language."))
                return
            translator = GoogleTranslator(source=src_code, target=tgt_code)
            result = translator.translate(text)
            self.after(0, lambda: self._set_result(result))
            self.after(0, lambda: self.status_var.set("✅  Translation complete!"))
        except Exception as exc:
            self.after(0, lambda: messagebox.showerror("Translation Error", str(exc)))
            self.after(0, lambda: self.status_var.set("❌  Translation failed."))

    # ── text-to-speech ────────────────────────────────────────────────────────
    def _speak(self):
        if not TTS_AVAILABLE:
            messagebox.showinfo("TTS Unavailable",
                                "Install gTTS & pygame:\n  pip install gtts pygame")
            return
        result = self.tgt_text.get("1.0", "end-1c").strip()
        if not result:
            messagebox.showwarning("Nothing to speak", "Translate something first.")
            return
        tgt_code = LANGUAGES[self.tgt_var.get()]
        threading.Thread(target=self._do_speak,
                         args=(result, tgt_code), daemon=True).start()

    def _do_speak(self, text, lang):
        try:
            tts  = gTTS(text=text, lang=lang)
            tmp  = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
            tts.save(tmp.name)
            tmp.close()
            pygame.mixer.init()
            pygame.mixer.music.load(tmp.name)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                pygame.time.Clock().tick(10)
            os.unlink(tmp.name)
            self.after(0, lambda: self.status_var.set("🔊  Done speaking."))
        except Exception as exc:
            self.after(0, lambda: messagebox.showerror("TTS Error", str(exc)))


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = TranslationApp()
    app.mainloop()
