import os
import glob
import time
import pickle
import fitz  # PyMuPDF
import numpy as np
import streamlit as st
from google import genai
from google.genai import types

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY", "").strip())

st.set_page_config(page_title="Personal Study RAG", page_icon="📚", layout="centered")
st.title("📚 Personal Study Assistant")

INDEX_FILE = "sem4_index.pkl"
SUBJECTS = sorted([d for d in os.listdir("courses") if os.path.isdir(os.path.join("courses", d))])

# 1. Index all PDFs across the 6 folders with automatic Free-Tier rate-limit handling
@st.cache_resource
def get_index():
    if os.path.exists(INDEX_FILE):
        with open(INDEX_FILE, "rb") as f:
            return pickle.load(f)

    records = []
    for pdf_path in glob.glob("courses/**/*.pdf", recursive=True):
        rel_path = os.path.relpath(pdf_path, "courses")
        parts = rel_path.split(os.sep)
        subject = parts[0] if len(parts) > 1 else "General"
        filename = os.path.basename(pdf_path)

        doc = fitz.open(pdf_path)
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text") or ""
            has_images = len(page.get_images()) > 0 or len(page.get_drawings()) > 15

            # 1500-char chunks cut total API requests nearly in half while keeping full context
            for i in range(0, len(text), 1500):
                snippet = text[i:i+1500].strip()
                if len(snippet) > 40:
                    records.append({
                        "subject": subject,
                        "pdf_path": pdf_path,
                        "filename": filename,
                        "page": page_num + 1,
                        "has_images": has_images,
                        "text": f"[{subject} | {filename} | Page {page_num + 1}]\n{snippet}"
                    })
        doc.close()

    all_vectors = []
    texts = [r["text"] for r in records]
    batch_size = 50  # 50 chunks per batch stays safely under 100 requests/min limit

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        while True:
            try:
                res = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=batch
                )
                all_vectors.extend([e.values for e in res.embeddings])
                time.sleep(35)  # Safe pacing for Free Tier (max 100 items/min)
                break
            except Exception as e:
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    time.sleep(20)  # Wait out the rate limit automatically and retry
                else:
                    raise e

    data = (records, np.array(all_vectors))
    with open(INDEX_FILE, "wb") as f:
        pickle.dump(data, f)
    return data

with st.spinner("Indexing your 6 subjects (takes ~2-3 mins on first load to stay within free API limits)..."):
    records, vectors = get_index()

# 2. Separate Chat Session & History per Subject
if "chats" not in st.session_state:
    st.session_state.chats = {}
if "histories" not in st.session_state:
    st.session_state.histories = {sub: [] for sub in SUBJECTS}
if "active_subject" not in st.session_state:
    st.session_state.active_subject = SUBJECTS[0]

col1, col2 = st.columns([3, 1])
with col1:
    selected_subject = st.selectbox(
        "Choose Subject Chat:",
        SUBJECTS,
        index=SUBJECTS.index(st.session_state.active_subject)
    )
    st.session_state.active_subject = selected_subject
with col2:
    st.write("")
    if st.button("Clear Chat"):
        st.session_state.histories[selected_subject] = []
        if selected_subject in st.session_state.chats:
            del st.session_state.chats[selected_subject]
        st.rerun()

if "turn_images" not in st.session_state:
    st.session_state.turn_images = []

# 3. Retrieval Tool locked strictly to the active subject
def search_subject_notes(query: str) -> str:
    """Search ONLY the currently selected subject's PDFs for topics, formulas, diagrams, and definitions."""
    sub = st.session_state.active_subject
    valid_indices = np.array([i for i, r in enumerate(records) if r["subject"] == sub])

    if len(valid_indices) == 0:
        return f"No PDFs found in the {sub} folder."

    q_vec = client.models.embed_content(
        model="gemini-embedding-001",
        contents=query
    ).embeddings[0].values

    scores = np.dot(vectors[valid_indices], q_vec)
    top_local = np.argsort(scores)[-5:][::-1]
    top_global = valid_indices[top_local]

    seen_pages = set()
    for idx in top_global:
        rec = records[idx]
        page_key = (rec["pdf_path"], rec["page"])
        if rec["has_images"] and page_key not in seen_pages and len(seen_pages) < 2:
            seen_pages.add(page_key)
            st.session_state.turn_images.append({
                "caption": f"{rec['filename']} — Page {rec['page']}",
                "pdf_path": rec["pdf_path"],
                "page": rec["page"]
            })

    return "\n---\n".join(records[i]["text"] for i in top_global)

def render_pdf_page(pdf_path, page_num):
    doc = fitz.open(pdf_path)
    page = doc[page_num - 1]
    pix = page.get_pixmap(dpi=150)
    img_bytes = pix.tobytes("png")
    doc.close()
    return img_bytes

system_prompt = """
You are a strict fourth-semester engineering study assistant.
1. ALWAYS call `search_subject_notes` before answering.
2. Answer strictly from the retrieved course notes and cite [PDF Name | Page].
3. Format all mathematical equations cleanly using LaTeX ($...$ for inline, $$...$$ for block formulas).
4. When explaining state machines (TOC), circuits (ADC), trees/graphs (DAA), or pipelines (CA/SPOS), also draw a clean ASCII diagram in a code block alongside your explanation.
5. If the user enters a broad topic name, list all subtopics, formulas, and key points found in the notes.
6. If something is not in the notes, say clearly that it is not covered in the uploaded PDFs.
"""

if selected_subject not in st.session_state.chats:
    st.session_state.chats[selected_subject] = client.chats.create(
        model="gemini-2.5-flash",
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=[search_subject_notes],
            temperature=0.2,
        )
    )

st.caption(f"Currently in **{selected_subject}** chat (isolated history & PDFs)")

# 4. Render ONLY the active subject's chat history & saved PDF page images
for msg in st.session_state.histories[selected_subject]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        for img in msg.get("images", []):
            st.image(img["bytes"], caption=img["caption"], use_container_width=True)

# 5. Chat Input for the active subject
if prompt := st.chat_input(f"Ask anything in {selected_subject}..."):
    st.session_state.histories[selected_subject].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    st.session_state.turn_images = []
    with st.chat_message("assistant"):
        with st.spinner(f"Searching {selected_subject} notes..."):
            response = st.session_state.chats[selected_subject].send_message(prompt)
            st.markdown(response.text)

            rendered_imgs = []
            for img_info in st.session_state.turn_images:
                img_bytes = render_pdf_page(img_info["pdf_path"], img_info["page"])
                st.image(img_bytes, caption=img_info["caption"], use_container_width=True)
                rendered_imgs.append({"bytes": img_bytes, "caption": img_info["caption"]})

    st.session_state.histories[selected_subject].append({
        "role": "assistant",
        "content": response.text,
        "images": rendered_imgs
    })
    
