import os
import glob
import time
import pickle
import fitz  # PyMuPDF
import numpy as np
import streamlit as st
from google import genai
from google.genai import types

# 1. Initialize Gemini Client cleanly
api_key = os.environ.get("GEMINI_API_KEY", "").strip()
client = genai.Client(api_key=api_key)

st.set_page_config(page_title="Personal Study Assistant", page_icon="📚", layout="centered")

# 2. Dynamically load your 6 subject folders
SUBJECTS = sorted([d for d in os.listdir("courses") if os.path.isdir(os.path.join("courses", d))])
if not SUBJECTS:
    st.error("No subject folders found inside courses/.")
    st.stop()

# 3. Initialize isolated per-subject state so chat history NEVER collapses or mixes
for sub in SUBJECTS:
    if f"hist_{sub}" not in st.session_state:
        st.session_state[f"hist_{sub}"] = []

if "active_subject" not in st.session_state or st.session_state.active_subject not in SUBJECTS:
    st.session_state.active_subject = SUBJECTS[0]

# 4. Left Sidebar Navigation (Like ChatGPT / Claude)
with st.sidebar:
    st.header("📚 Subjects")
    selected_subject = st.radio(
        "Select Subject:",
        SUBJECTS,
        index=SUBJECTS.index(st.session_state.active_subject),
        label_visibility="collapsed"
    )
    st.session_state.active_subject = selected_subject

    st.divider()
    msg_count = len(st.session_state[f"hist_{selected_subject}"])
    st.caption(f"Messages in {selected_subject}: {msg_count}")

    if st.button("🗑️ Clear Current Chat", use_container_width=True):
        st.session_state[f"hist_{selected_subject}"] = []
        if f"chat_{selected_subject}" in st.session_state:
            del st.session_state[f"chat_{selected_subject}"]
        st.rerun()

st.title(f"📖 {selected_subject}")

# 5. Fast, Cached Per-Subject Indexer (3000-char chunks = 1-2 batches max, then 0.0s forever)
@st.cache_resource(show_spinner=False)
def get_subject_index(subject: str):
    index_file = f"index_{subject}.pkl"
    if os.path.exists(index_file):
        with open(index_file, "rb") as f:
            return pickle.load(f)

    records = []
    pdf_files = sorted(glob.glob(f"courses/{subject}/**/*.pdf", recursive=True))
    for pdf_path in pdf_files:
        filename = os.path.basename(pdf_path)
        doc = fitz.open(pdf_path)
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text") or ""
            # Detects embedded images OR vector diagrams (circuits, state machines, flowcharts)
            has_diagram = len(page.get_images()) > 0 or len(page.get_drawings()) > 8

            for i in range(0, len(text), 3000):
                snippet = text[i:i+3000].strip()
                if len(snippet) > 40:
                    records.append({
                        "subject": subject,
                        "pdf_path": pdf_path,
                        "filename": filename,
                        "page": page_num + 1,
                        "has_diagram": has_diagram,
                        "text": f"[{subject} | {filename} | Page {page_num + 1}]\n{snippet}"
                    })
        doc.close()

    if not records:
        return [], np.array([])

    all_vectors = []
    texts = [r["text"] for r in records]
    batch_size = 95
    total_batches = (len(texts) + batch_size - 1) // batch_size

    progress_bar = st.progress(0, text=f"Loading {subject} notes (0/{total_batches})...")

    for b_idx, i in enumerate(range(0, len(texts), batch_size), start=1):
        batch = texts[i:i+batch_size]
        while True:
            try:
                res = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=batch
                )
                all_vectors.extend([e.values for e in res.embeddings])
                progress_bar.progress(b_idx / total_batches, text=f"Loading {subject} notes ({b_idx}/{total_batches})...")
                if b_idx < total_batches:
                    time.sleep(2)
                break
            except Exception as e:
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    progress_bar.progress(b_idx / total_batches, text=f"Free API rate limit pause (15s) for {subject}...")
                    time.sleep(15)
                else:
                    raise e

    progress_bar.empty()
    data = (records, np.array(all_vectors))
    with open(index_file, "wb") as f:
        pickle.dump(data, f)
    return data

records, vectors = get_subject_index(selected_subject)

# Helper to render crisp PNG of PDF pages containing diagrams/images
@st.cache_data(show_spinner=False)
def render_pdf_page(pdf_path: str, page_num: int) -> bytes:
    doc = fitz.open(pdf_path)
    page = doc[page_num - 1]
    pix = page.get_pixmap(dpi=150)
    img_bytes = pix.tobytes("png")
    doc.close()
    return img_bytes

# 6. Grounded Retrieval Tool (Isolated to active subject + collects diagram pages)
current_turn_pages = []

def search_subject_notes(query: str) -> str:
    """Search ONLY the currently selected subject's PDFs for topics, formulas, diagrams, and definitions."""
    if len(records) == 0:
        return f"No PDFs found in {selected_subject}."

    q_vec = client.models.embed_content(
        model="gemini-embedding-001",
        contents=query
    ).embeddings[0].values

    scores = np.dot(vectors, q_vec)
    top_idx = np.argsort(scores)[-4:][::-1]

    seen_pages = { (p["pdf_path"], p["page"]) for p in current_turn_pages }
    for idx in top_idx:
        rec = records[idx]
        page_key = (rec["pdf_path"], rec["page"])
        if rec["has_diagram"] and page_key not in seen_pages and len(current_turn_pages) < 2:
            seen_pages.add(page_key)
            current_turn_pages.append({
                "caption": f"{rec['filename']} — Page {rec['page']}",
                "pdf_path": rec["pdf_path"],
                "page": rec["page"]
            })

    return "\n---\n".join(records[i]["text"] for i in top_idx)

system_prompt = """
You are a strict fourth-semester engineering study assistant.
1. ALWAYS call `search_subject_notes` before answering any question or topic.
2. Answer strictly using the retrieved course notes and cite [PDF Name | Page].
3. Format all equations and mathematical formulas cleanly using LaTeX ($...$ for inline, $$...$$ for block formulas).
4. Whenever explaining state machines (TOC), circuits/waveforms (ADC), trees/graphs (DAA), or architectures/pipelines (CA/SPOS), draw a clean ASCII diagram in a code block alongside your explanation.
5. If the user types a broad topic name, list all subtopics, formulas, and key points covered under that topic in the notes.
6. If a topic is missing from the notes, state clearly that it is not covered in the uploaded PDFs.
"""

# 7. Isolated Gemini Chat Session per Subject
if f"chat_{selected_subject}" not in st.session_state:
    st.session_state[f"chat_{selected_subject}"] = client.chats.create(
        model="gemini-2.5-flash",
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=[search_subject_notes],
            temperature=0.2,
        )
    )

# 8. Render Active Subject's Full Saved History & Diagrams
for msg in st.session_state[f"hist_{selected_subject}"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        for img in msg.get("images", []):
            st.image(img["bytes"], caption=img["caption"], use_container_width=True)

# 9. Always-Visible Bottom Chat Input Bar
if prompt := st.chat_input(f"Ask a topic or question in {selected_subject}..."):
    st.session_state[f"hist_{selected_subject}"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    current_turn_pages.clear()
    with st.chat_message("assistant"):
        with st.spinner(f"Searching {selected_subject} notes..."):
            response = st.session_state[f"chat_{selected_subject}"].send_message(prompt)
            answer_text = response.text or "No response generated."
            st.markdown(answer_text)

            rendered_imgs = []
            for p_info in current_turn_pages:
                img_bytes = render_pdf_page(p_info["pdf_path"], p_info["page"])
                st.image(img_bytes, caption=p_info["caption"], use_container_width=True)
                rendered_imgs.append({"bytes": img_bytes, "caption": p_info["caption"]})

    st.session_state[f"hist_{selected_subject}"].append({
        "role": "assistant",
        "content": answer_text,
        "images": rendered_imgs
    })
    
