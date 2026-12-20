"""
rag_engine.py - indexing + retrieval for the study RAG app.

No Streamlit calls in here, so it is safe to use from a background thread
and from build_index.py (run at Render build time).
"""
import os
import re
import threading

import fitz  # PyMuPDF
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
COURSES_DIR = os.path.join(BASE_DIR, "courses")
CACHE_DIR = os.path.join(BASE_DIR, "index_cache")

INDEX_VERSION = 3
CHUNK_CHARS = 1100   # smaller chunks = more precise retrieval
OVERLAP = 200        # overlap so sentences are not cut off between chunks

_LEADING_WORDS = re.compile(
    r"^(what is|what are|what do you mean by|define|explain|describe|derive|"
    r"write (a )?(short )?note on|short note on|tell me about|about|"
    r"difference between|differentiate between|state|list)\s+",
    re.I,
)


# --------------------------------------------------------------------------
# Subjects / files
# --------------------------------------------------------------------------
def _pdfs(folder):
    return sorted(
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith(".pdf")
    )


def list_subjects():
    """Subfolders of courses/ that contain at least one PDF."""
    if not os.path.isdir(COURSES_DIR):
        return []
    out = []
    for d in sorted(os.listdir(COURSES_DIR)):
        p = os.path.join(COURSES_DIR, d)
        if os.path.isdir(p) and not d.startswith(".") and _pdfs(p):
            out.append(d)
    return out


def _signature(subject):
    folder = os.path.join(COURSES_DIR, subject)
    if not os.path.isdir(folder):
        return []
    return [(os.path.basename(p), os.path.getsize(p)) for p in _pdfs(folder)]


# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------
def _chunk_text(text):
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []
    if len(text) <= CHUNK_CHARS:
        return [text]
    out, i = [], 0
    while i < len(text):
        j = min(i + CHUNK_CHARS, len(text))
        if j < len(text):
            lo = i + CHUNK_CHARS // 2
            k = max(text.rfind("\n", lo, j), text.rfind(". ", lo, j))
            if k != -1:
                j = k + 1
        piece = text[i:j].strip()
        if len(piece) > 30:
            out.append(piece)
        if j >= len(text):
            break
        i = max(j - OVERLAP, i + 1)
    return out


# --------------------------------------------------------------------------
# Index
# --------------------------------------------------------------------------
class SubjectIndex:
    def __init__(self, subject, payload):
        self.subject = subject
        self.sig = payload["sig"]
        self.pdf_names = payload["pdf_names"]      # display names (no .pdf)
        self.pdf_files = payload["pdf_files"]      # file names
        self.chunks = payload["chunks"]            # (pdf_i, page, text)
        self.vec = payload["vec"]
        self.mat = payload["mat"]
        self.stats = payload["stats"]
        self._lower = None

    def pdf_path(self, pdf_i):
        return os.path.join(COURSES_DIR, self.subject, self.pdf_files[pdf_i])

    def search(self, query, k=6, min_score=0.05):
        """Return up to k best passages: dicts with pdf, page, text, score, path."""
        if self.mat is None or not self.chunks:
            return []
        q = query.strip()
        if not q:
            return []
        qv = self.vec.transform([q])
        if qv.nnz == 0:
            return []
        sims = (self.mat @ qv.T).toarray().ravel()
        n = min(40, sims.size)
        cand = np.argpartition(-sims, n - 1)[:n]
        cand = cand[np.argsort(-sims[cand])]

        # Re-rank: reward chunks that contain the exact topic phrase
        phrase = _LEADING_WORDS.sub("", q.lower()).strip(" ?.!:")
        use_phrase = 2 <= len(phrase) <= 60
        scored = []
        for ci in cand:
            s = float(sims[ci])
            if s <= 0:
                continue
            if use_phrase:
                low = self.chunks[ci][2].lower()
                if phrase in low:
                    s += 0.25
                    if phrase in low[:160]:
                        s += 0.10
            scored.append((s, int(ci)))
        scored.sort(reverse=True)
        if not scored:
            return []

        best = scored[0][0]
        floor = max(min_score, 0.30 * best)
        picked, per_page = [], {}
        for s, ci in scored:
            if s < floor and picked:
                break
            if s < min_score:
                break
            pdf_i, page, text = self.chunks[ci]
            key = (pdf_i, page)
            if per_page.get(key, 0) >= 2:
                continue
            per_page[key] = per_page.get(key, 0) + 1
            picked.append(
                {
                    "pdf": self.pdf_names[pdf_i],
                    "page": page,
                    "text": text,
                    "score": round(s, 3),
                    "path": self.pdf_path(pdf_i),
                }
            )
            if len(picked) >= k:
                break
        return picked


def build_index(subject):
    folder = os.path.join(COURSES_DIR, subject)
    pdf_paths = _pdfs(folder) if os.path.isdir(folder) else []
    pdf_names, pdf_files, chunks = [], [], []
    stats = {"pdfs": 0, "pages": 0, "chunks": 0, "empty_pages": {}, "errors": []}

    for pi, path in enumerate(pdf_paths):
        fname = os.path.basename(path)
        pdf_files.append(fname)
        pdf_names.append(os.path.splitext(fname)[0])
        try:
            doc = fitz.open(path)
        except Exception as e:  # corrupt / encrypted PDF
            stats["errors"].append(f"{fname}: {type(e).__name__}")
            continue
        stats["pdfs"] += 1
        empty = 0
        with doc:
            for pno in range(doc.page_count):
                try:
                    text = doc[pno].get_text("text") or ""
                except Exception:
                    text = ""
                stats["pages"] += 1
                if len(text.strip()) < 20:
                    empty += 1
                    continue
                for c in _chunk_text(text):
                    chunks.append((pi, pno + 1, c))
        if empty:
            stats["empty_pages"][pdf_names[pi]] = empty

    stats["chunks"] = len(chunks)
    vec, mat = None, None
    if chunks:
        # file name is added to the searchable text, so "unit 3 modulation" matches
        texts = [f"{pdf_names[pi]} {t}" for pi, _, t in chunks]
        vec = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w[\w\-]*\b",
            dtype=np.float32,
        )
        mat = vec.fit_transform(texts).tocsr()

    return {
        "v": INDEX_VERSION,
        "sig": _signature(subject),
        "pdf_names": pdf_names,
        "pdf_files": pdf_files,
        "chunks": chunks,
        "vec": vec,
        "mat": mat,
        "stats": stats,
    }


def get_or_build(subject):
    """Load the saved index if the PDFs are unchanged, otherwise build (and save) it."""
    cache = os.path.join(CACHE_DIR, f"{subject}.joblib")
    sig = _signature(subject)
    if os.path.exists(cache):
        try:
            payload = joblib.load(cache)
            if payload.get("v") == INDEX_VERSION and payload.get("sig") == sig:
                return SubjectIndex(subject, payload)
        except Exception:
            pass
    payload = build_index(subject)
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        tmp = cache + ".tmp"
        joblib.dump(payload, tmp, compress=3)
        os.replace(tmp, cache)
    except Exception:
        pass
    return SubjectIndex(subject, payload)


class IndexStore:
    """Thread-safe per-subject index holder with background warm-up."""

    def __init__(self):
        self._idx = {}
        self._locks = {}
        self._guard = threading.Lock()

    def _lock(self, subject):
        with self._guard:
            return self._locks.setdefault(subject, threading.Lock())

    def get(self, subject):
        with self._lock(subject):
            idx = self._idx.get(subject)
            if idx is None or idx.sig != _signature(subject):
                idx = get_or_build(subject)
                self._idx[subject] = idx
            return idx

    def peek(self, subject):
        return self._idx.get(subject)

    def is_building(self, subject):
        return self._lock(subject).locked()

    def start_warmup(self):
        def work():
            for s in list_subjects():
                try:
                    self.get(s)
                except Exception:
                    pass

        threading.Thread(target=work, daemon=True, name="index-warmup").start()


# --------------------------------------------------------------------------
# Page images (only for pages that really contain a picture / diagram)
# --------------------------------------------------------------------------
def _has_visual(page):
    area = page.rect.width * page.rect.height
    if area <= 0:
        return False
    try:
        for info in page.get_image_info():
            r = fitz.Rect(info["bbox"])
            if r.width * r.height >= 0.08 * area:   # ignore logos / icons
                return True
    except Exception:
        pass
    try:
        return len(page.get_drawings()) >= 40       # vector diagrams / circuits
    except Exception:
        return False


def render_visual_page(pdf_path, page_no, zoom=1.6):
    """PNG bytes of the page if it has a real picture/diagram, else None."""
    try:
        with fitz.open(pdf_path) as doc:
            page = doc[page_no - 1]
            if not _has_visual(page):
                return None
            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
            return pix.tobytes("png")
    except Exception:
        return None
