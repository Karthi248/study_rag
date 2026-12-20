"""Pre-builds the search index for every subject.

Run automatically on Render by setting the Build Command to:
    pip install -r requirements.txt && python build_index.py
Then the app starts with the indexes already built (no waiting on first question).
"""
import time

import rag_engine as rag

if __name__ == "__main__":
    for subject in rag.list_subjects():
        t = time.time()
        idx = rag.get_or_build(subject)
        s = idx.stats
        print(
            f"{subject}: {s['pdfs']} PDFs, {s['pages']} pages, {s['chunks']} passages "
            f"({time.time() - t:.1f}s)"
        )
        for name, n in s["empty_pages"].items():
            print(f"   warning: {name} has {n} pages with no readable text (scanned?)")
        for err in s["errors"]:
            print(f"   error: {err}")
