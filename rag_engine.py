"""
rag_engine.py - indexing + retrieval for the study RAG app.

No Streamlit calls in here, so it is safe to use from a background thread
and from build_index.py (run at Render build time).
"""
import functools
import math
import os
import re
import threading

import fitz  # PyMuPDF
import joblib
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
COURSES_DIR = os.path.join(BASE_DIR, "courses")
CACHE_DIR = os.path.join(BASE_DIR, "index_cache")

INDEX_VERSION = 4
CHUNK_CHARS = 1100   # small chunks are used to RANK pages precisely
OVERLAP = 200
MAX_PAGE_CHARS = 6000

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
# Text analysis: lower-case, stop words out, light stemming, "8" == "eight"
# (module-level functions so the saved index can be pickled)
# --------------------------------------------------------------------------
_NUM_WORDS = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen", "twenty",
]
_W2N = {w: i for i, w in enumerate(_NUM_WORDS)}
_SUFFIXES = (
    "ations", "ation", "ators", "ator", "ating", "ated", "ates", "ate", "ings", "ions",
    "ion", "ing", "ers", "er", "ors", "or", "ies", "ied", "ed", "es", "ly", "s", "e", "y",
)


@functools.lru_cache(maxsize=200000)
def _stem(w):
    if len(w) <= 3:
        return w
    for suf in _SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            if suf == "s" and w.endswith("ss"):
                continue
            return w[: -len(suf)]
    return w


def _base(text):
    """Searchable tokens of a text (stems, numbers normalised to digits)."""
    out = []
    for t in re.findall(r"[a-z0-9]+", text.lower()):
        if t.isdigit():
            out.append(t)
        elif t in _W2N:
            out.append(str(_W2N[t]))
        elif t in ENGLISH_STOP_WORDS:
            continue
        else:
            out.append(_stem(t))
    return out


def analyze(text):
    return _base(text)


def topic_phrase(question):
    """'What is amplitude modulation?' -> ('amplitude modulation', ['amplitud', 'modul'])"""
    p = _LEADING_WORDS.sub("", question.strip().lower()).strip(" ?.!:,")
    return p, _base(p)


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
        self.pdf_names = payload["pdf_names"]
        self.pdf_files = payload["pdf_files"]
        self.chunks = payload["chunks"]        # (pdf_i, page, text) - used for ranking
        self.pages = payload["pages"]          # (pdf_i, page) -> full page text
        self.vec = payload["vec"]
        self.mat = payload["mat"]
        self.stats = payload["stats"]

    def pdf_path(self, pdf_i):
        return os.path.join(COURSES_DIR, self.subject, self.pdf_files[pdf_i])

    def _page_dict(self, pi, pg, score, context):
        return {
            "pdf": self.pdf_names[pi],
            "pdf_i": pi,
            "page": pg,
            "text": self.pages[(pi, pg)][:MAX_PAGE_CHARS],
            "score": round(float(score), 3),
            "path": self.pdf_path(pi),
            "context": context,
        }

    def search_pages(self, queries, n_pages=5, min_score=0.05):
        """
        queries: [(text, weight), ...]. Chunks are used to RANK; what is returned is
        WHOLE PAGES (plus the neighbouring page of the best hits), so lists and
        multi-paragraph explanations are never cut in half.
        """
        if self.mat is None or not self.chunks:
            return []
        sims = None
        for text, w in queries:
            text = (text or "").strip()
            if not text:
                continue
            qv = self.vec.transform([text])
            if qv.nnz == 0:
                continue
            s = (self.mat @ qv.T).toarray().ravel() * w
            sims = s if sims is None else np.maximum(sims, s)
        if sims is None or sims.size == 0 or float(sims.max()) <= 0:
            return []

        n = min(80, sims.size)
        cand = np.argpartition(-sims, n - 1)[:n]

        phrase_text, ptoks = topic_phrase(queries[0][0])
        use_phrase = 1 <= len(ptoks) <= 5
        pj = " " + " ".join(ptoks) + " " if use_phrase else ""

        per_page = {}
        for ci in cand:
            s = float(sims[ci])
            if s <= 0:
                continue
            pi, pg, text = self.chunks[ci]
            if use_phrase:
                joined = " " + " ".join(_base(text)) + " "
                if pj in joined:
                    s += 0.25
                    if pj in " " + " ".join(_base(text[:160])) + " ":
                        s += 0.10
            per_page.setdefault((pi, pg), []).append(s)

        ranked = []
        for key, lst in per_page.items():
            lst.sort(reverse=True)
            score = lst[0] + 0.3 * (lst[1] if len(lst) > 1 else 0) + 0.1 * (lst[2] if len(lst) > 2 else 0)
            ranked.append((score, key))
        ranked.sort(reverse=True)
        if not ranked or ranked[0][0] < min_score:
            return []
        best = ranked[0][0]
        main = [(s, k) for s, k in ranked if s >= max(min_score, 0.35 * best)][:n_pages]

        chosen = {k: (s, False) for s, k in main}
        for rank, (s, (pi, pg)) in enumerate(main):
            extra = []
            if rank < 3:
                extra.append((pi, pg + 1))   # lists / explanations continue on the next page
            if rank == 0:
                extra.append((pi, pg - 1))   # the heading is often on the page before
            for k in extra:
                if k in self.pages and k not in chosen and len(self.pages[k].strip()) > 40:
                    chosen[k] = (s * 0.5, True)

        pdf_best = {}
        for (pi, _), (s, _) in chosen.items():
            pdf_best[pi] = max(pdf_best.get(pi, 0), s)
        keys = sorted(chosen, key=lambda k: (-pdf_best[k[0]], k[0], k[1]))
        return [self._page_dict(pi, pg, *chosen[(pi, pg)]) for pi, pg in keys]

    def coverage(self, question, pages):
        """Does the topic phrase of the question literally appear in the retrieved pages?"""
        phrase, toks = topic_phrase(question)
        if not (1 <= len(toks) <= 5):
            return "", None
        pj = " " + " ".join(toks) + " "
        found = [p for p in pages if pj in " " + " ".join(_base(p["text"])) + " "]
        return phrase, found


def build_index(subject):
    folder = os.path.join(COURSES_DIR, subject)
    pdf_paths = _pdfs(folder) if os.path.isdir(folder) else []
    pdf_names, pdf_files, chunks, pages = [], [], [], {}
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
                clean = re.sub(r"[ \t]+", " ", text)
                clean = re.sub(r"\n{3,}", "\n\n", clean).strip()
                pages[(pi, pno + 1)] = clean
                for c in _chunk_text(text):
                    chunks.append((pi, pno + 1, c))
        if empty:
            stats["empty_pages"][pdf_names[pi]] = empty

    stats["chunks"] = len(chunks)
    vec, mat = None, None
    if chunks:
        texts = [f"{pdf_names[pi]} {t}" for pi, _, t in chunks]
        vec = TfidfVectorizer(analyzer=analyze, sublinear_tf=True, dtype=np.float32)
        mat = vec.fit_transform(texts).tocsr()

    return {
        "v": INDEX_VERSION,
        "sig": _signature(subject),
        "pdf_names": pdf_names,
        "pdf_files": pdf_files,
        "chunks": chunks,
        "pages": pages,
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
_CAPTION = re.compile(r"^\s*(fig\.?|figure)\b", re.I)
_GENERIC = {_stem(w) for w in (
    "draw", "diagram", "figure", "fig", "show", "explain", "define", "describe", "give",
    "write", "tell", "difference", "derive", "note", "short", "brief", "please", "meaning",
)}


def query_terms(text):
    return {t for t in _base(text) if t not in _GENERIC}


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


def pick_figures(pdf_path, page_no, terms, fallback=False, max_figs=2):
    """
    Figures on one page that match the question terms.
    Returns [{'box': [x0,y0,x1,y1], 'caption': str, 'overlap': int}] (empty if none).
    fallback=True: if nothing matches, return the largest figure on the page.
    """
    try:
        with fitz.open(pdf_path) as doc:
            figs = find_figures(doc[page_no - 1])
        if not figs:
            return []
        terms = set(terms)
        for f in figs:
            f["overlap"] = len(query_terms(f["text"] + " " + f["caption"]) & terms)
        need = max(1, math.ceil(0.5 * len(terms)))
        figs.sort(key=lambda f: (-f["overlap"], -_area(f["box"])))
        chosen = [f for f in figs if f["overlap"] >= need][:max_figs]
        if not chosen and fallback:
            chosen = [max(figs, key=lambda f: _area(f["box"]))]
        return [
            {"box": [round(x, 1) for x in f["box"]], "caption": f["caption"], "overlap": f["overlap"]}
            for f in chosen
        ]
    except Exception:
        return []


def render_clip(pdf_path, page_no, box, zoom=2.0):
    """PNG bytes of just the clipped region of a page."""
    try:
        with fitz.open(pdf_path) as doc:
            page = doc[page_no - 1]
            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=fitz.Rect(*box), alpha=False)
            return pix.tobytes("png")
    except Exception:
        return None
