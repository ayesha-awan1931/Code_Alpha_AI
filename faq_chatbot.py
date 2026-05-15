"""
CodeAlpha AI Internship — Task 2: Chatbot for FAQs
====================================================
• NLP preprocessing with NLTK (tokenise, lemmatise, stop-word removal)
• TF-IDF vectorisation + cosine similarity for intent matching
• Fallback to sequence-matcher for short inputs
• Clean Tkinter chat UI (dark theme)

Install dependencies:
    pip install nltk scikit-learn

Run:
    python faq_chatbot.py
"""

import tkinter as tk
from tkinter import scrolledtext
import threading
import re
import math
from collections import Counter

# ── NLTK bootstrap ────────────────────────────────────────────────────────────
try:
    import nltk
    for pkg in ("punkt", "wordnet", "stopwords", "punkt_tab",
                "averaged_perceptron_tagger"):
        try:
            nltk.data.find(f"tokenizers/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)
    from nltk.tokenize import word_tokenize
    from nltk.stem     import WordNetLemmatizer
    from nltk.corpus   import stopwords
    STOP_WORDS = set(stopwords.words("english"))
    LEMMATIZER = WordNetLemmatizer()
    NLTK_OK    = True
except Exception:
    NLTK_OK = False
    STOP_WORDS = set()

# ── scikit-learn ──────────────────────────────────────────────────────────────
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise        import cosine_similarity
    SK_OK = True
except ImportError:
    SK_OK = False

# ─────────────────────────────────────────────────────────────────────────────
#  FAQ DATABASE  (extend freely)
# ─────────────────────────────────────────────────────────────────────────────
FAQS = [
    # CodeAlpha / Internship
    ("What is CodeAlpha?",
     "CodeAlpha is a leading software development company focused on driving innovation "
     "in emerging technologies. It offers internship programmes in AI, web development, "
     "cyber security, and more."),
    ("What perks does the CodeAlpha internship offer?",
     "Interns receive an Offer Letter, QR-verified Completion Certificate, Unique ID "
     "Certificate, Letter of Recommendation (performance-based), placement support, and "
     "resume building guidance."),
    ("How many tasks must I complete for the certificate?",
     "You must complete at least 2 or 3 out of the 4 listed tasks. Submitting only one "
     "task is considered incomplete and no certificate will be issued."),
    ("How do I submit my completed tasks?",
     "Submit through the Submission Form shared in your WhatsApp group. Also upload "
     "source code to GitHub (repo: CodeAlpha_ProjectName) and post a video on LinkedIn "
     "tagging @CodeAlpha."),
    ("What is the contact information for CodeAlpha?",
     "Website: www.codealpha.tech | WhatsApp: +91 9336576683 | "
     "Email: services@codealpha.tech"),

    # AI / Machine Learning
    ("What is Artificial Intelligence?",
     "Artificial Intelligence (AI) is the simulation of human intelligence in machines "
     "programmed to think, learn, and solve problems autonomously."),
    ("What is machine learning?",
     "Machine learning is a subset of AI where algorithms learn patterns from data "
     "and improve their performance without being explicitly programmed."),
    ("What is deep learning?",
     "Deep learning uses multi-layered neural networks to model complex patterns in "
     "data, achieving state-of-the-art results in vision, speech, and NLP tasks."),
    ("What is NLP?",
     "Natural Language Processing (NLP) is the branch of AI that enables computers "
     "to understand, interpret, and generate human language."),
    ("What is an LSTM?",
     "Long Short-Term Memory (LSTM) is a type of recurrent neural network (RNN) "
     "capable of learning long-term dependencies, widely used in sequence modelling "
     "tasks such as text generation and music generation."),
    ("What is YOLO?",
     "YOLO (You Only Look Once) is a real-time object detection algorithm that "
     "processes an entire image in one forward pass, making it extremely fast."),
    ("What is cosine similarity?",
     "Cosine similarity measures the cosine of the angle between two vectors in a "
     "multi-dimensional space. Values close to 1 mean the vectors are similar, "
     "used widely in text matching and recommendation systems."),
    ("What is TF-IDF?",
     "TF-IDF (Term Frequency-Inverse Document Frequency) is a numerical statistic "
     "that reflects how important a word is to a document in a collection, commonly "
     "used to vectorise text for similarity comparison."),

    # Python / Libraries
    ("What is Python?",
     "Python is a high-level, interpreted programming language known for its "
     "readability and extensive ecosystem of libraries, making it the dominant "
     "language for AI and data science."),
    ("What is OpenCV?",
     "OpenCV (Open Source Computer Vision Library) is an open-source library for "
     "real-time computer vision tasks including image processing, video capture, "
     "and object detection."),
    ("What is music21?",
     "music21 is a Python toolkit for analysing, searching, and transforming musical "
     "scores and MIDI files, often used to preprocess data for AI music generation."),

    # General greetings
    ("Hello",            "Hello! How can I help you today?"),
    ("Hi",               "Hi there! Ask me anything about CodeAlpha or AI."),
    ("How are you?",     "I'm a bot, but I'm doing great! What can I help you with?"),
    ("What can you do?", "I can answer FAQs about CodeAlpha internships, AI concepts, "
                         "Python libraries, and more. Just ask!"),
    ("Thank you",        "You're welcome! Feel free to ask more questions."),
    ("Bye",              "Goodbye! Best of luck with your internship. 🎓"),
]

QUESTIONS = [q for q, _ in FAQS]
ANSWERS   = {q: a for q, a in FAQS}

# ─────────────────────────────────────────────────────────────────────────────
#  NLP helpers
# ─────────────────────────────────────────────────────────────────────────────
def preprocess(text: str) -> str:
    """Lowercase, remove punctuation, tokenise, remove stop-words, lemmatise."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    if NLTK_OK:
        tokens = word_tokenize(text)
        tokens = [LEMMATIZER.lemmatize(t) for t in tokens
                  if t not in STOP_WORDS and len(t) > 1]
    else:
        tokens = [t for t in text.split() if t not in STOP_WORDS and len(t) > 1]
    return " ".join(tokens)


def _cosine_sim_manual(a: str, b: str) -> float:
    """Fallback cosine similarity without sklearn."""
    va, vb = Counter(a.split()), Counter(b.split())
    all_w  = set(va) | set(vb)
    dot    = sum(va[w] * vb[w] for w in all_w)
    mag_a  = math.sqrt(sum(v ** 2 for v in va.values()))
    mag_b  = math.sqrt(sum(v ** 2 for v in vb.values()))
    return dot / (mag_a * mag_b) if mag_a and mag_b else 0.0


# Build TF-IDF matrix once at startup
_processed_questions = [preprocess(q) for q in QUESTIONS]
if SK_OK:
    _vectoriser = TfidfVectorizer()
    _tfidf_mat  = _vectoriser.fit_transform(_processed_questions)


def find_best_answer(user_input: str, threshold: float = 0.20) -> str:
    """Return the best-match answer or a fallback message."""
    proc = preprocess(user_input)

    if SK_OK:
        vec   = _vectoriser.transform([proc])
        sims  = cosine_similarity(vec, _tfidf_mat).flatten()
        best_idx  = int(sims.argmax())
        best_score = float(sims[best_idx])
    else:
        sims       = [_cosine_sim_manual(proc, q) for q in _processed_questions]
        best_idx   = sims.index(max(sims))
        best_score = sims[best_idx]

    if best_score >= threshold:
        return ANSWERS[QUESTIONS[best_idx]]

    return ("I'm sorry, I don't have a specific answer for that. "
            "Try rephrasing, or contact CodeAlpha at services@codealpha.tech.")


# ─────────────────────────────────────────────────────────────────────────────
#  GUI
# ─────────────────────────────────────────────────────────────────────────────
class ChatbotApp(tk.Tk):
    BG     = "#0d1117"
    PANEL  = "#161b22"
    BORDER = "#30363d"
    ACCENT = "#58a6ff"
    USER_C = "#3fb950"
    BOT_C  = "#e6edf3"
    MUTED  = "#8b949e"
    FONT   = ("Courier New", 12)
    FONT_B = ("Courier New", 12, "bold")
    FONT_H = ("Helvetica", 20, "bold")

    def __init__(self):
        super().__init__()
        self.title("CodeAlpha — FAQ Chatbot")
        self.configure(bg=self.BG)
        self.geometry("760x580")
        self.resizable(True, True)
        self._build_ui()
        self._bot_say(
            "👋  Hello! I'm the CodeAlpha FAQ Bot.\n"
            "Ask me about the internship, AI concepts, or Python libraries.\n"
            "Type 'help' for example questions."
        )

    def _build_ui(self):
        # header
        hdr = tk.Frame(self, bg=self.BG, pady=14)
        hdr.pack(fill="x")
        tk.Label(hdr, text="🤖  CodeAlpha FAQ Chatbot",
                 font=self.FONT_H, bg=self.BG, fg=self.ACCENT).pack()
        tk.Label(hdr, text="NLP-powered · TF-IDF + Cosine Similarity",
                 font=("Helvetica", 10), bg=self.BG, fg=self.MUTED).pack()

        # chat window
        chat_frame = tk.Frame(self, bg=self.PANEL,
                              highlightthickness=1,
                              highlightbackground=self.BORDER)
        chat_frame.pack(fill="both", expand=True, padx=20, pady=(0, 10))

        self.chat_area = scrolledtext.ScrolledText(
            chat_frame, font=self.FONT, bg=self.PANEL, fg=self.BOT_C,
            relief="flat", state="disabled", wrap="word",
            padx=14, pady=10, insertbackground=self.ACCENT
        )
        self.chat_area.pack(fill="both", expand=True)
        self.chat_area.tag_config("user", foreground=self.USER_C)
        self.chat_area.tag_config("bot",  foreground=self.BOT_C)
        self.chat_area.tag_config("label_user", foreground=self.USER_C,
                                  font=self.FONT_B)
        self.chat_area.tag_config("label_bot",  foreground=self.ACCENT,
                                  font=self.FONT_B)

        # input row
        inp_row = tk.Frame(self, bg=self.BG)
        inp_row.pack(fill="x", padx=20, pady=(0, 16))

        self.inp_var = tk.StringVar()
        inp = tk.Entry(inp_row, textvariable=self.inp_var,
                       font=("Helvetica", 13), bg=self.PANEL, fg=self.BOT_C,
                       insertbackground=self.ACCENT, relief="flat",
                       highlightthickness=1, highlightbackground=self.BORDER)
        inp.pack(side="left", fill="x", expand=True, ipady=8, padx=(0, 10))
        inp.bind("<Return>", lambda _: self._on_send())
        inp.focus_set()

        tk.Button(inp_row, text="Send ➤",
                  font=("Helvetica", 12, "bold"),
                  bg=self.ACCENT, fg=self.BG, relief="flat",
                  activebackground="#79c0ff", activeforeground=self.BG,
                  padx=18, pady=6, cursor="hand2",
                  command=self._on_send).pack(side="left")

    # ── chat helpers ──────────────────────────────────────────────────────────
    def _append(self, tag_label, label, tag_body, text):
        self.chat_area.config(state="normal")
        self.chat_area.insert("end", label, tag_label)
        self.chat_area.insert("end", text + "\n\n", tag_body)
        self.chat_area.config(state="disabled")
        self.chat_area.see("end")

    def _user_say(self, text):
        self._append("label_user", "You:  ", "user", text)

    def _bot_say(self, text):
        self._append("label_bot", "Bot:  ", "bot", text)

    # ── send logic ────────────────────────────────────────────────────────────
    def _on_send(self):
        text = self.inp_var.get().strip()
        if not text:
            return
        self.inp_var.set("")
        self._user_say(text)

        # special commands
        if text.lower() == "help":
            examples = (
                "Example questions you can ask:\n"
                "• What is CodeAlpha?\n"
                "• How many tasks must I complete?\n"
                "• What is machine learning?\n"
                "• What is YOLO?\n"
                "• What is cosine similarity?\n"
                "• How do I submit my tasks?"
            )
            self._bot_say(examples)
            return
        if text.lower() in ("clear", "cls"):
            self.chat_area.config(state="normal")
            self.chat_area.delete("1.0", "end")
            self.chat_area.config(state="disabled")
            self._bot_say("Chat cleared! Ask me something.")
            return

        threading.Thread(target=self._respond, args=(text,), daemon=True).start()

    def _respond(self, text):
        answer = find_best_answer(text)
        self.after(0, lambda: self._bot_say(answer))


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = ChatbotApp()
    app.mainloop()
