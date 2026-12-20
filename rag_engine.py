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
# Figures: crop ONLY the diagram / picture, never the whole page
# --------------------------------------------------------------------------
_STOP = {
    "is", "are", "of", "in", "to", "an", "the", "and", "or", "for", "on", "at", "by",
    "it", "its", "as", "be", "do", "does", "what", "how", "why", "when", "which", "with",
    "from", "this", "that", "give", "write", "show", "explain", "define", "describe",
    "draw", "diagram", "figure", "fig", "about", "me", "my", "please", "tell",
    "difference", "between", "derive", "note", "short", "brief", "can", "you",
}
_CAPTION = re.compile(r"^\s*(fig\.?|figure)\b", re.I)


def query_terms(text):
    return {t for t in re.findall(r"[a-z0-9]{2,}", text.lower()) if t not in _STOP}


def _inter(a, b, tol=0.0):
    return not (a[2] + tol < b[0] or b[2] + tol < a[0] or a[3] + tol < b[1] or b[3] + tol < a[1])


def _union(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _area(a):
    return max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])


def merge_boxes(boxes, tol):
    """Repeatedly merge boxes that touch or are within `tol` points of each other."""
    boxes = [tuple(b) for b in boxes]
    changed = True
    while changed:
        changed, out = False, []
        while boxes:
            a = boxes.pop()
            i = 0
            while i < len(boxes):
                if _inter(a, boxes[i], tol):
                    a = _union(a, boxes.pop(i))
                    changed = True
                    i = 0
                else:
                    i += 1
            out.append(a)
        boxes = out
    return boxes


def find_figures(page):
    """Return [{'box': (x0,y0,x1,y1), 'text': str, 'caption': str}] for pictures/diagrams."""
    W, H = page.rect.width, page.rect.height
    A = W * H
    if A <= 0:
        return []
    regions = []

    # 1) embedded pictures (also catches formulas stored as images)
    try:
        for info in page.get_image_info():
            b = tuple(info["bbox"])
            w, h, a = b[2] - b[0], b[3] - b[1], _area(b)
            if w < 50 or h < 18 or a < 0.008 * A or a > 0.9 * A:
                continue
            if a < 0.05 * A and (b[3] < 0.10 * H or b[1] > 0.90 * H):
                continue  # logo in header/footer
            regions.append(b)
    except Exception:
        pass

    # 2) vector drawings (state diagrams, circuits, block diagrams, graphs)
    try:
        drawings = page.get_drawings()
    except Exception:
        drawings = []
    if 0 < len(drawings) <= 1500:
        boxes = []
        for d in drawings:
            r = d.get("rect")
            if r is None:
                continue
            b = (r.x0, r.y0, r.x1, r.y1)
            w, h = b[2] - b[0], b[3] - b[1]
            if w > 0.9 * W or (w > 0.6 * W and h < 4) or (h > 0.6 * H and w < 4):
                continue  # page borders, rules, banners
            if w * h > 0.85 * A:
                continue
            boxes.append(b)
        for m in merge_boxes(boxes, 12):
            if (m[2] - m[0]) >= 60 and (m[3] - m[1]) >= 30 and _area(m) >= 0.01 * A:
                regions.append(m)

    regions = merge_boxes(regions, 6)

    try:
        blocks = [
            (b[0], b[1], b[2], b[3], b[4].strip())
            for b in page.get_text("blocks")
            if b[6] == 0 and b[4].strip()
        ]
    except Exception:
        blocks = []

    figs = []
    for r in regions:
        box = r
        for tb in blocks:  # short labels sitting on the diagram
            if len(tb[4]) <= 90 and _inter(box, tb[:4], 0):
                box = _union(box, tb[:4])
        caption = ""
        for tb in blocks:  # "Fig 3.2 ..." caption just below or above
            if not _CAPTION.match(tb[4]):
                continue
            overlap_x = min(box[2], tb[2]) - max(box[0], tb[0])
            below = 0 <= tb[1] - box[3] <= 45
            above = 0 <= box[1] - tb[3] <= 30
            if overlap_x > 0 and (below or above):
                caption = " ".join(tb[4].split())
                box = _union(box, tb[:4])
                break
        box = (max(0, box[0] - 6), max(0, box[1] - 6), min(W, box[2] + 6), min(H, box[3] + 6))
        inside = " ".join(tb[4] for tb in blocks if _inter(box, tb[:4], 0))
        figs.append({"box": box, "text": inside, "caption": caption})
    return figs


def extract_figures(pdf_path, page_no, terms, max_figs=2, zoom=2.0):
    """Cropped PNGs of the figures on one page that best match the question terms.
    Returns [{'png': bytes, 'caption': str}] - an empty list if the page has no figure."""
    try:
        with fitz.open(pdf_path) as doc:
            page = doc[page_no - 1]
            figs = find_figures(page)
            if not figs:
                return []
            for f in figs:
                f["overlap"] = len(query_terms(f["text"] + " " + f["caption"]) & set(terms))
            figs.sort(key=lambda f: (-f["overlap"], -_area(f["box"])))
            chosen = [f for f in figs if f["overlap"] > 0][:max_figs] or figs[:1]
            out = []
            for f in chosen:
                pix = page.get_pixmap(
                    matrix=fitz.Matrix(zoom, zoom), clip=fitz.Rect(*f["box"]), alpha=False
                )
                out.append({"png": pix.tobytes("png"), "caption": f["caption"]})
            return out
    except Exception:
        return []
